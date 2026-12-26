package gowebp

import (
    //------------------------------
    //general
    //------------------------------
    "io"
    "bufio"
    "bytes"
    "context"
    "math/bits"
    "runtime"
    "slices"
    "sync"
    "encoding/binary"
    //------------------------------
    //imaging
    //------------------------------
    "image"
    //------------------------------
    //errors
    //------------------------------
    "errors"
    //------------------------------
    //vp8 (lossy)
    //------------------------------
    "github.com/linzeyan/webp-go/internal/vp8enc"
)

// Options holds configuration settings for WebP encoding.
//
// Fields:
//   - UseExtendedFormat: If true, wraps the VP8L frame inside a VP8X container
//     to enable metadata support. This does not affect image compression or
//     encoding itself, as VP8L remains the encoding format. Setting any of
//     ICCProfile/EXIF/XMP also forces the VP8X container automatically.
//   - Lossy: If true, encode as VP8 (lossy). Otherwise (default) encode as
//     VP8L (lossless), preserving existing behavior byte-for-byte.
//   - Quality: Lossy quality in [0, 100]. Higher values preserve more
//     detail. Default (when zero) is 75. Ignored when Lossy is false.
//   - Method: For lossy, the speed/quality tradeoff in [0, 6]; higher values
//     spend more time searching for better compression (default 4). For
//     lossless, Method doubles as an effort knob: 0 keeps the fast default
//     output, while any positive value searches for the smallest predictor
//     tile size and color-cache size (slower, smaller; the decoded pixels are
//     unchanged either way).
//   - ICCProfile: Raw ICC color-profile bytes. When non-empty they are
//     emitted as an ICCP chunk (before the image data) inside a VP8X
//     container. Empty means no profile is written.
//   - EXIF: Raw EXIF metadata bytes, emitted as an EXIF chunk after the
//     image data. Empty means no EXIF chunk is written.
//   - XMP: Raw XMP metadata bytes, emitted as an "XMP " chunk after the
//     image data. Empty means no XMP chunk is written.
//   - NearLossless: Lossless-path only. 0 (default) is exact lossless. A
//     positive value is the maximum number of low bits the encoder may drop
//     from R/G/B in smooth regions (alpha and edges are kept exact), trading a
//     small, bounded per-channel error for smaller files. Sensible range is
//     1..5; larger values lose more. Ignored when Lossy is true.
type Options struct {
    UseExtendedFormat   bool
    Lossy               bool
    Quality             float32
    Method              int
    ICCProfile          []byte
    EXIF                []byte
    XMP                 []byte
    NearLossless        int
}

// Animation holds configuration settings for WebP animations.
//
// It allows encoding a sequence of frames with individual timing and disposal options,
// supporting features like looping and background color settings.
//
// Fields:
//   - Images: A list of frames to be displayed in sequence.
//   - Durations: Timing for each frame in milliseconds, matching the Images slice.
//   - Disposals: Disposal methods for frames after display; 0 = keep, 1 = clear to background.
//   - LoopCount: Number of times the animation should repeat; 0 means infinite looping.
//   - BackgroundColor: Canvas background color in BGRA order, used for clear operations.
type Animation struct {
    Images              []image.Image
    Durations           []uint
    Disposals           []uint
    LoopCount           uint16
    BackgroundColor     uint32
}

// Encode writes the provided image.Image to the specified io.Writer in WebP format.
//
// This function always encodes the image using VP8L (lossless WebP). If `UseExtendedFormat`
// is enabled, it wraps the VP8L frame inside a VP8X container, allowing the use of metadata
// such as EXIF, ICC color profiles, or XMP metadata.
//
// Note: VP8L already supports transparency, so VP8X is **not required** for alpha support.
//
// Parameters:
//   w   - The destination writer where the encoded WebP image will be written.
//   img - The input image to be encoded.
//   o   - Pointer to Options containing encoding settings:
//         - UseExtendedFormat: If true, wraps the image in a VP8X container to enable 
//           extended WebP features like metadata.
//
// Returns:
//   An error if encoding fails or writing to the io.Writer encounters an issue.
func Encode(w io.Writer, img image.Image, o *Options) error {
    return EncodeContext(context.Background(), w, img, o)
}

// EncodeContext behaves like Encode but aborts early, returning ctx.Err(),
// when ctx is cancelled. Cancellation is checked before encoding starts, and
// again every few rows of the image.
func EncodeContext(ctx context.Context, w io.Writer, img image.Image, o *Options) error {
    if err := ctx.Err(); err != nil {
        return err
    }
    if o != nil && o.Lossy {
        return encodeLossy(ctx, w, img, o)
    }

    stream, hasAlpha, err := writeBitStream(ctx, img, losslessEffort(o), nearLosslessLevel(o))
    if err != nil {
        return err
    }

    meta := optionsMetadata(o)

    // Chunk order per the WebP container spec: VP8X, ICCP, VP8L, EXIF, XMP.
    var parts [][]byte
    if (o != nil && o.UseExtendedFormat) || meta.has() {
        parts = appendChunkVP8X(parts, img.Bounds(), hasAlpha, false, meta)
    }
    parts = appendMetaChunk(parts, "ICCP", meta.icc)
    parts = appendChunk(parts, "VP8L", stream.Bytes())
    parts = appendMetaChunk(parts, "EXIF", meta.exif)
    parts = appendMetaChunk(parts, "XMP ", meta.xmp)

    return writeFile(w, parts)
}

// writeFile writes the RIFF header and the chunks of a WebP file.
func writeFile(w io.Writer, parts [][]byte) error {
    size := 4
    for _, p := range parts {
        size += len(p)
    }

    // bufio keeps the first error and returns it from Flush.
    b := bufio.NewWriter(w)
    b.WriteString("RIFF")
    binary.Write(b, binary.LittleEndian, uint32(size))
    b.WriteString("WEBP")
    for _, p := range parts {
        b.Write(p)
    }
    return b.Flush()
}

// appendChunk appends a RIFF chunk, padded to an even length.
func appendChunk(parts [][]byte, fourCC string, payload []byte) [][]byte {
    header := binary.LittleEndian.AppendUint32([]byte(fourCC), uint32(len(payload)))
    parts = append(parts, header, payload)
    if len(payload)&1 == 1 {
        parts = append(parts, []byte{0})
    }
    return parts
}

// encodeLossy produces a VP8-coded .webp file. When the source image has
// alpha, the VP8 (opaque color) chunk is paired with an ALPH chunk
// carrying the alpha plane inside a VP8X container (spec section 2 /
// WebP container spec "Alpha").
func encodeLossy(ctx context.Context, w io.Writer, img image.Image, o *Options) error {
    if o.Quality < 0 || o.Quality > 100 {
        return errors.New("Options.Quality must be in [0, 100]")
    }
    if o.Method < 0 || o.Method > 6 {
        return errors.New("Options.Method must be in [0, 6]")
    }
    q := o.Quality
    if q == 0 {
        q = 75
    }

    meta := optionsMetadata(o)
    alpha := vp8enc.ExtractAlpha(img)
    if alpha == nil && !meta.has() {
        // Fully opaque, no metadata: simple VP8 container, byte-for-byte
        // identical to prior releases.
        return vp8enc.EncodeWebPContext(ctx, w, img, vp8enc.EncodeOptions{
            Quality: q,
            Method:  o.Method,
        })
    }

    // Alpha and/or metadata require the VP8X container. Chunk order per the
    // WebP container spec: VP8X, ICCP, [ALPH], VP8, EXIF, XMP.
    var vp8buf bytes.Buffer
    if err := vp8enc.EncodeFrameContext(ctx, &vp8buf, img, vp8enc.EncodeOptions{
        Quality: q,
        Method:  o.Method,
    }); err != nil {
        return err
    }

    parts := appendChunkVP8X(nil, img.Bounds(), alpha != nil, false, meta)
    parts = appendMetaChunk(parts, "ICCP", meta.icc)
    if alpha != nil {
        payload, err := alphaPayload(ctx, alpha, img.Bounds().Dx(), img.Bounds().Dy())
        if err != nil {
            return err
        }
        parts = appendChunk(parts, "ALPH", payload)
    }
    parts = appendChunk(parts, "VP8 ", vp8buf.Bytes())
    parts = appendMetaChunk(parts, "EXIF", meta.exif)
    parts = appendMetaChunk(parts, "XMP ", meta.xmp)

    return writeFile(w, parts)
}

// alphaPayload returns the payload of an ALPH chunk: a header byte and the
// alpha plane, VP8L-compressed (method 1) when that is smaller than raw
// (method 0). Filter and preprocessing are always 0 in the current
// implementation.
//
// Header byte layout is RRMMFFCC where CC is compression method, FF is
// filter, MM is preprocessing, RR is reserved (must be 0).
//
// The compressed plane is an image whose green channel carries the alpha
// values, without the 5-byte VP8L header (magic + dimensions + alpha flag +
// version): the ALPH decoder synthesizes it from the VP8X-level dimensions.
func alphaPayload(ctx context.Context, alpha []byte, w, h int) ([]byte, error) {
    pixels := make([]uint32, len(alpha))
    for i, a := range alpha {
        pixels[i] = opaqueBlack | uint32(a) << 8
    }

    stream, err := encodePixels(ctx, pixels, w, h, true, defaultTransforms, 0, 0)
    if err != nil {
        return nil, err
    }

    payload := stream.Bytes()[4:]
    if len(payload) > len(alpha) {
        return append([]byte{0}, alpha...), nil
    }
    payload[0] = 1
    return payload, nil
}

// EncodeAll writes the provided animation sequence to the specified io.Writer in WebP format.
//
// This function encodes a list of frames as a WebP animation using the VP8X container, which
// supports features like looping, frame timing, disposal methods, and background color settings.
// Each frame is individually compressed using the VP8L (lossless) format.
//
// Note: Even if `UseExtendedFormat` is not explicitly set, animations always use the VP8X container
// because it is required for WebP animation support.
//
// Parameters:
//   w   - The destination writer where the encoded WebP animation will be written.
//   ani - Pointer to Animation containing the frames and animation settings:
//         - Images: List of frames to encode.
//         - Durations: Display times for each frame in milliseconds.
//         - Disposals: Disposal methods after frame display (keep or clear).
//         - LoopCount: Number of times the animation should loop (0 = infinite).
//         - BackgroundColor: Background color for the canvas, used when clearing.
//   o   - Pointer to Options containing additional encoding settings:
//         - UseExtendedFormat: Currently unused for animations, but accepted for consistency.
//
// Returns:
//   An error if encoding fails or writing to the io.Writer encounters an issue.
func EncodeAll(w io.Writer, ani *Animation, o *Options) error {
    return EncodeAllContext(context.Background(), w, ani, o)
}

// EncodeAllContext behaves like EncodeAll but aborts with ctx.Err() when ctx
// is cancelled. Cancellation is checked before each frame is encoded, which
// is the granularity that matters for long multi-frame animations.
func EncodeAllContext(ctx context.Context, w io.Writer, ani *Animation, o *Options) error {
    frames, alpha, err := writeFrames(ctx, ani, o)
    if err != nil {
        return err
    }

    var bounds image.Rectangle
    for _, img := range ani.Images {
        bounds.Max.X = max(img.Bounds().Max.X, bounds.Max.X)
        bounds.Max.Y = max(img.Bounds().Max.Y, bounds.Max.Y)
    }

    meta := optionsMetadata(o)

    // Chunk order per the WebP container spec: VP8X, ICCP, ANIM+frames,
    // EXIF, XMP.
    anim := binary.LittleEndian.AppendUint32(nil, ani.BackgroundColor)
    anim = binary.LittleEndian.AppendUint16(anim, ani.LoopCount)

    parts := appendChunkVP8X(nil, bounds, alpha, true, meta)
    parts = appendMetaChunk(parts, "ICCP", meta.icc)
    parts = appendChunk(parts, "ANIM", anim)
    parts = append(parts, frames...)
    parts = appendMetaChunk(parts, "EXIF", meta.exif)
    parts = appendMetaChunk(parts, "XMP ", meta.xmp)

    return writeFile(w, parts)
}

// metadata bundles the optional ICC/EXIF/XMP payloads pulled from Options so
// they can be threaded through the chunk writers without widening every
// signature with three more slices.
type metadata struct {
    icc  []byte
    exif []byte
    xmp  []byte
}

// has reports whether any metadata payload is present, i.e. whether the VP8X
// container must be emitted even when the caller did not set UseExtendedFormat.
func (m metadata) has() bool {
    return len(m.icc) > 0 || len(m.exif) > 0 || len(m.xmp) > 0
}

// optionsMetadata extracts the metadata payloads from Options, tolerating a nil
// Options pointer (the common "encode with defaults" call).
func optionsMetadata(o *Options) metadata {
    if o == nil {
        return metadata{}
    }
    return metadata{icc: o.ICCProfile, exif: o.EXIF, xmp: o.XMP}
}

// appendMetaChunk appends a metadata chunk (ICCP/EXIF/XMP). It is a no-op for
// empty payloads so callers can invoke it unconditionally.
func appendMetaChunk(parts [][]byte, fourCC string, payload []byte) [][]byte {
    if len(payload) == 0 {
        return parts
    }
    return appendChunk(parts, fourCC, payload)
}

func appendChunkVP8X(parts [][]byte, bounds image.Rectangle, flagAlpha, flagAni bool, meta metadata) [][]byte {
    buf := &bytes.Buffer{}
    writeChunkVP8X(buf, bounds, flagAlpha, flagAni, meta)
    return append(parts, buf.Bytes())
}

func writeChunkVP8X(buf *bytes.Buffer, bounds image.Rectangle, flagAlpha, flagAni bool, meta metadata) {
    buf.Write([]byte("VP8X"))
    binary.Write(buf, binary.LittleEndian, uint32(10))

    // VP8X feature flags byte (WebP container spec): Rsv Rsv I L E X A R.
    var flags byte
    if flagAni {
        flags |= 1 << 1 // A: animation
    }

    if flagAlpha {
        flags |= 1 << 4 // L: alpha
    }

    if len(meta.icc) > 0 {
        flags |= 1 << 5 // I: ICC profile
    }

    if len(meta.exif) > 0 {
        flags |= 1 << 3 // E: EXIF metadata
    }

    if len(meta.xmp) > 0 {
        flags |= 1 << 2 // X: XMP metadata
    }

    binary.Write(buf, binary.LittleEndian, flags)
    buf.Write([]byte{0x00, 0x00, 0x00})

    dx := bounds.Dx() - 1
    dy := bounds.Dy() - 1

    buf.Write([]byte{byte(dx), byte(dx >> 8), byte(dx >> 16)})
    buf.Write([]byte{byte(dy), byte(dy >> 8), byte(dy >> 16)})
}

// writeFrames returns the ANMF chunks of an animation, in parts.
func writeFrames(ctx context.Context, ani *Animation, o *Options) ([][]byte, bool, error) {
    if len(ani.Images) == 0 {
        return nil, false, errors.New("must provide at least one image")
    }

    if len(ani.Images) != len(ani.Durations) {
        return nil, false, errors.New("mismatched image and durations lengths")
    }

    if len(ani.Images) != len(ani.Disposals) {
        return nil, false, errors.New("mismatched image and disposals lengths")
    }

    for i := 0; i < len(ani.Images); i++ {
        // The ANMF header writes each frame offset as Min/2 in a 24-bit field;
        // bitWriter.writeBits panics when the value does not fit. Min is
        // caller-supplied (e.g. a SubImage origin) and may be negative or
        // beyond the field range, so validate it before the offset is written.
        b := ani.Images[i].Bounds()
        if b.Min.X < 0 || b.Min.Y < 0 {
            return nil, false, errors.New("frame offset must be non-negative")
        }
        if b.Min.X/2 >= 1 << 24 || b.Min.Y/2 >= 1 << 24 {
            return nil, false, errors.New("frame offset out of range")
        }
        ani.Durations[i] = min(ani.Durations[i], 1 << 24 - 1)
        ani.Disposals[i] = min(ani.Disposals[i], 1)
    }

    lossy := o != nil && o.Lossy
    quality := float32(75)
    method := 0
    if o != nil && o.Quality != 0 {
        quality = o.Quality
    }
    if o != nil {
        method = o.Method
    }
    nearLossless := nearLosslessLevel(o)

    // Each frame's payload is encoded independently (frame encodes share no
    // mutable state), so they run concurrently. The ANMF stream is then
    // assembled in frame order, leaving the output byte-identical to a serial
    // run.
    n := len(ani.Images)
    payloads := make([][][]byte, n)
    alphas := make([]bool, n)
    err := parallelFor(ctx, n, func(i int) error {
        payload, alpha, err := encodeFramePayload(ctx, ani.Images[i], lossy, quality, method, nearLossless)
        if err != nil {
            return err
        }
        payloads[i] = payload
        alphas[i] = alpha
        return nil
    })
    if err != nil {
        return nil, false, err
    }

    var parts [][]byte
    var hasAlpha bool
    for i, img := range ani.Images {
        hasAlpha = hasAlpha || alphas[i]

        // ANMF payload = 16-byte frame header + sub-chunks (which already
        // contain their own headers + padding).
        size := 16
        for _, p := range payloads[i] {
            size += len(p)
        }

        w := &bitWriter{Buffer: &bytes.Buffer{}}
        w.writeBytes([]byte("ANMF"))
        w.writeBits(uint64(size), 32)

        // WebP specs requires frame offsets to be divided by 2
        w.writeBits(uint64(img.Bounds().Min.X/2), 24)
        w.writeBits(uint64(img.Bounds().Min.Y/2), 24)

        w.writeBits(uint64(img.Bounds().Dx()-1), 24)
        w.writeBits(uint64(img.Bounds().Dy()-1), 24)

        w.writeBits(uint64(ani.Durations[i]), 24)
        w.writeBits(uint64(ani.Disposals[i]), 1)
        w.writeBits(uint64(0), 1)
        w.writeBits(uint64(0), 6)

        parts = append(parts, w.Buffer.Bytes())
        parts = append(parts, payloads[i]...)
    }

    return parts, hasAlpha, nil
}

// lazyImage is an animation frame whose pixels are made when it is encoded. The
// command-line tool uses it to keep only the frames in memory that are being
// encoded. Load is called once per frame, from several goroutines, in roughly
// the order of the frames.
type lazyImage interface {
    Load() image.Image
}

// encodeFramePayload encodes a single animation frame into the sub-chunks that
// go inside its ANMF chunk (an optional ALPH chunk plus a VP8/VP8L one). It
// holds no shared state, so writeFrames can call it from many goroutines.
func encodeFramePayload(ctx context.Context, img image.Image, lossy bool, quality float32, method, nearLossless int) ([][]byte, bool, error) {
    if lazy, ok := img.(lazyImage); ok {
        img = lazy.Load()
    }

    if !lossy {
        stream, alpha, err := writeBitStream(ctx, img, method, nearLossless)
        if err != nil {
            return nil, false, err
        }
        return appendChunk(nil, "VP8L", stream.Bytes()), alpha, nil
    }

    var parts [][]byte
    alphaPlane := vp8enc.ExtractAlpha(img)
    if alphaPlane != nil {
        payload, err := alphaPayload(ctx, alphaPlane, img.Bounds().Dx(), img.Bounds().Dy())
        if err != nil {
            return nil, false, err
        }
        parts = appendChunk(parts, "ALPH", payload)
    }

    var vp8 bytes.Buffer
    if err := vp8enc.EncodeFrameContext(ctx, &vp8, img, vp8enc.EncodeOptions{
        Quality: quality,
        Method:  method,
    }); err != nil {
        return nil, false, err
    }
    return appendChunk(parts, "VP8 ", vp8.Bytes()), alphaPlane != nil, nil
}

// parallelFor runs fn(0..n-1) across up to GOMAXPROCS worker goroutines and
// returns the first error. fn must only touch state indexed by its argument
// (no cross-index sharing), which keeps the calls data-race free. ctx is polled
// before each item so a cancelled context aborts the remaining frames; a single
// item runs inline without spawning goroutines.
func parallelFor(ctx context.Context, n int, fn func(i int) error) error {
    if n <= 0 {
        return nil
    }
    if n == 1 {
        if err := ctx.Err(); err != nil {
            return err
        }
        return fn(0)
    }

    workers := runtime.GOMAXPROCS(0)
    if workers > n {
        workers = n
    }

    errs := make([]error, n)
    idx := make(chan int)
    var wg sync.WaitGroup
    for w := 0; w < workers; w++ {
        wg.Add(1)
        go func() {
            defer wg.Done()
            for i := range idx {
                if err := ctx.Err(); err != nil {
                    errs[i] = err
                    continue
                }
                errs[i] = fn(i)
            }
        }()
    }
    for i := 0; i < n; i++ {
        idx <- i
    }
    close(idx)
    wg.Wait()

    for _, err := range errs {
        if err != nil {
            return err
        }
    }
    return nil
}

// losslessEffort maps Options to the VP8L encoder effort. 0 (the default and
// the nil-Options case) keeps the fast, historically-stable output; a positive
// value opts into the color-cache search in writeBitStreamData. Method is
// reused as the lossless effort knob (it otherwise only affects lossy).
func losslessEffort(o *Options) int {
    if o == nil {
        return 0
    }
    return o.Method
}

func nearLosslessLevel(o *Options) int {
    if o == nil {
        return 0
    }
    return o.NearLossless
}

func writeBitStream(ctx context.Context, img image.Image, effort, nearLossless int) (*bytes.Buffer, bool, error) {
    if img == nil {
        return nil, false, errors.New("image is nil")
    }

    if img.Bounds().Dx() < 1 || img.Bounds().Dy() < 1 {
        return nil, false, errors.New("invalid image size")
    }

    if img.Bounds().Dx() > 1 << 14 || img.Bounds().Dy() > 1 << 14 {
        return nil, false, errors.New("invalid image size")
    }

    transforms := defaultTransforms
    if _, isIndexed := img.(*image.Paletted); isIndexed {
        transforms = paletteTransforms
    }

    pixels, opaque := flatten(img)
    stream, err := encodePixels(ctx, pixels, img.Bounds().Dx(), img.Bounds().Dy(), opaque, transforms, effort, nearLossless)
    return stream, !opaque, err
}

var (
    defaultTransforms = [4]bool{transformPredict: true, transformSubGreen: true}
    paletteTransforms = [4]bool{transformColorIndexing: true}
)

// encodePixels returns a whole VP8L bit stream. It uses pixels as its working
// memory.
func encodePixels(ctx context.Context, pixels []uint32, width, height int, opaque bool, transforms [4]bool, effort, nearLossless int) (*bytes.Buffer, error) {
    isIndexed := transforms[transformColorIndexing]

    var near []uint32
    if nearLossless > 0 && !isIndexed {
        near = slices.Clone(pixels)
        applyNearLossless(near, width, height, nearLossless)
    }

    // Auto-palette: a non-indexed image with <= 256 distinct colors (logos,
    // screenshots, line art) often packs far smaller via the color-indexing
    // transform. Try it under effort and keep it only when it wins.
    tryPalette := effort > 0 && !isIndexed && hasFewColors(pixels)

    data, err := encodeData(ctx, pixels, width, height, opaque, transforms, effort)
    if err != nil {
        return nil, err
    }

    // Near-lossless: also encode a precision-reduced copy and keep whichever
    // is smaller. Discretization shrinks noisy/photographic content but can
    // grow clean synthetic gradients, so the fallback guarantees the output is
    // never larger than plain lossless while honoring the error bound.
    if near != nil {
        nearData, err := encodeData(ctx, near, width, height, opaque, transforms, effort)
        if err != nil {
            return nil, err
        }
        if nearData.Len() < data.Len() {
            data = nearData
        }
    }

    if tryPalette {
        palData, err := encodeData(ctx, pixels, width, height, opaque, paletteTransforms, effort)
        if err != nil {
            return nil, err
        }
        if palData.Len() < data.Len() {
            data = palData
        }
    }

    if data.Len() % 2 != 0 {
        data.WriteByte(0x00)
    }

    return data, nil
}

// hasFewColors reports whether there are at most 256 distinct colors, the
// precondition for the color-indexing (palette) transform. It bails out as
// soon as a 257th color appears, so it is cheap on full-color images.
func hasFewColors(pixels []uint32) bool {
    table := &colorTable{}
    for i, p := range pixels {
        if i > 0 && p == pixels[i - 1] {
            continue
        }
        if table.number(p) < 0 {
            return false
        }
    }
    return true
}

// defaultPredictBits is the predictor-transform tile size (in bits; 1<<4 = 16
// px tiles) used by the fast path and as the historical default.
const defaultPredictBits = 4

// defaultCacheBits is the color-cache size (in bits) used by the fast path.
const defaultCacheBits = 4

// predictBitsCandidates are the predictor-transform tile sizes the effort
// search tries (2..6 → 4..64 px tiles). Smaller tiles adapt the predictor more
// finely but cost more block-image overhead; the best tradeoff is image-
// dependent, so we measure real encoded size for each.
var predictBitsCandidates = []int{2, 3, 4, 5, 6}

// encodeData produces a VP8L bit stream, running the effort search when
// effort > 0. The search leaves pixels as they are, the fast path does not.
func encodeData(ctx context.Context, pixels []uint32, width, height int, opaque bool, transforms [4]bool, effort int) (*bytes.Buffer, error) {
    var best *mainImage
    cacheBits := defaultCacheBits

    if effort <= 0 {
        best = &mainImage{pixels: pixels}
        if err := best.prepare(ctx, width, height, opaque, transforms, defaultPredictBits); err != nil {
            return nil, err
        }
    } else {
        var err error
        if best, err = searchPredictBits(ctx, pixels, width, height, opaque, transforms); err != nil {
            return nil, err
        }
        if cacheBits, err = bestCacheBits(ctx, best.pixels, best.copies); err != nil {
            return nil, err
        }
    }

    writePixels(best.w, best.pixels, best.copies, true, cacheBits)
    best.w.alignByte()
    return best.w.Buffer, nil
}

// searchPredictBits prepares the image with the predictor tile size that
// encodes smallest. The candidates are compared with the default color cache;
// because defaultPredictBits is among them and bestCacheBits tries the default
// cache, the result is never larger than the effort-0 output.
func searchPredictBits(ctx context.Context, pixels []uint32, width, height int, opaque bool, transforms [4]bool) (*mainImage, error) {
    candidates := []int{defaultPredictBits}
    if transforms[transformPredict] {
        candidates = predictBitsCandidates
    }

    var best, next *mainImage
    bestLen := 0
    for _, bits := range candidates {
        if next == nil {
            next = &mainImage{}
        }

        next.pixels = append(next.pixels[:0], pixels...)
        if err := next.prepare(ctx, width, height, opaque, transforms, bits); err != nil {
            return nil, err
        }

        if n := (next.w.bitLen() + pixelsBitLen(next.pixels, next.copies, defaultCacheBits) + 7) / 8; best == nil || n < bestLen {
            bestLen = n
            best, next = next, best
        }
    }
    return best, nil
}

// mainImage is an image that is ready for its last step: w holds the header
// and the transforms, pixels what they left to write.
type mainImage struct {
    w       *bitWriter
    pixels  []uint32
    copies  [][]copyRun
}

func (m *mainImage) prepare(ctx context.Context, width, height int, opaque bool, transforms [4]bool, predictBits int) error {
    m.w = &bitWriter{Buffer: &bytes.Buffer{}}
    writeBitStreamHeader(m.w, width, height, !opaque)

    var err error
    m.pixels, width, err = writeTransforms(ctx, m.w, m.pixels, width, height, defaultCacheBits, predictBits, transforms)
    if err != nil {
        return err
    }

    m.copies, err = findCopies(ctx, m.pixels, width)
    return err
}

func writeBitStreamHeader(w *bitWriter, width, height int, hasAlpha bool) {
    w.writeBits(0x2f, 8)

    w.writeBits(uint64(width - 1), 14)
    w.writeBits(uint64(height - 1), 14)

    if hasAlpha {
        w.writeBits(1, 1)
    } else {
        w.writeBits(0, 1)
    }

    w.writeBits(0, 3)
}

// writeTransforms applies the transforms to pixels, in place, and writes what a
// decoder needs to undo them. It returns the pixels that are left and their new
// width.
func writeTransforms(ctx context.Context, w *bitWriter, pixels []uint32, width, height, colorCacheBits, predictBits int, transforms [4]bool) ([]uint32, int, error) {
    if transforms[transformColorIndexing] {
        w.writeBits(1, 1)
        w.writeBits(3, 2)
       
        pal, pw, err := applyPaletteTransform(pixels, width, height)
        if err != nil {
            return nil, 0, err
        }

        width = pw
        pixels = pixels[:width * height]
       
        w.writeBits(uint64(len(pal) - 1), 8);
        writeImageData(w, pal, len(pal), false, colorCacheBits);
    }

    if transforms[transformSubGreen] {
        w.writeBits(1, 1)
        w.writeBits(2, 2)

        applySubtractGreenTransform(pixels)
    }

    if transforms[transformColor] {
        w.writeBits(1, 1)
        w.writeBits(1, 2)

        bits, bw, _, blocks := applyColorTransform(pixels, width, height)

        w.writeBits(uint64(bits - 2), 3);
        writeImageData(w, blocks, bw, false, colorCacheBits)
    }

    if transforms[transformPredict] {
        w.writeBits(1, 1)
        w.writeBits(0, 2)

        bits, bw, _, blocks, err := applyPredictTransform(ctx, pixels, width, height, predictBits)
        if err != nil {
            return nil, 0, err
        }

        w.writeBits(uint64(bits - 2), 3);
        writeImageData(w, blocks, bw, false, colorCacheBits)
    }

    w.writeBits(0, 1) // end of transform

    return pixels, width, nil
}

// maxLosslessCacheBits is the largest VP8L color-cache size (in bits) the
// search considers. The spec allows 1..11; 0 means no cache.
const maxLosslessCacheBits = 11

// bestCacheBits returns the color-cache size (in bits, 0 = no cache) that
// encodes the main image data smallest. Because VP8L is lossless, the choice
// only affects size, never the decoded pixels.
func bestCacheBits(ctx context.Context, pixels []uint32, copies [][]copyRun) (int, error) {
    best, bestBits := 0, -1
    for cb := 0; cb <= maxLosslessCacheBits; cb++ {
        if err := ctx.Err(); err != nil {
            return 0, err
        }
        if bits := pixelsBitLen(pixels, copies, cb); bestBits < 0 || bits < bestBits {
            best, bestBits = cb, bits
        }
    }
    return best, nil
}

func writeImageData(w *bitWriter, pixels []uint32, width int, isRecursive bool, colorCacheBits int) {
    copies, _ := findCopies(context.Background(), pixels, width)
    writePixels(w, pixels, copies, isRecursive, colorCacheBits)
}

// pixelsBitLen returns the number of bits writePixels writes for a main image.
func pixelsBitLen(pixels []uint32, copies [][]copyRun, colorCacheBits int) int {
    w := &bitWriter{Buffer: &bytes.Buffer{}}
    histos := computeHistograms(pixels, copies, colorCacheBits)
    codes := writePixelsHeader(w, histos, true, colorCacheBits)
    return w.bitLen() + codedBitLen(histos, codes)
}

// writePixelsHeader writes everything that precedes the codes of the pixels.
func writePixelsHeader(w *bitWriter, histos [][]int, isRecursive bool, colorCacheBits int) [][]huffmanCode {
    if colorCacheBits > 0 {
        w.writeBits(1, 1)
        w.writeBits(uint64(colorCacheBits), 4) 
    } else {
        w.writeBits(0, 1)
    }

    if isRecursive {
        w.writeBits(0, 1)
    }

    var codes [][]huffmanCode
    for i := 0; i < 5; i++ {
        // WebP specs requires Huffman codes with maximum depth of 15
        c := buildhuffmanCodes(histos[i], 15)
        codes = append(codes, c)

        writehuffmanCodes(w, c)
    }
    return codes
}

// codedBitLen returns the number of bits of the codes and their extra bits.
func codedBitLen(histos [][]int, codes [][]huffmanCode) int {
    bits := 0
    for i, histo := range histos {
        for symbol, count := range histo {
            bits += count * max(codes[i][symbol].Depth, 0)
        }
    }
    for prefix, count := range histos[0][256:256 + 24] {
        bits += count * prefixEncodeBits(prefix)
    }
    for prefix, count := range histos[4] {
        bits += count * prefixEncodeBits(prefix)
    }
    return bits
}

func writePixels(w *bitWriter, pixels []uint32, copies [][]copyRun, isRecursive bool, colorCacheBits int) {
    histos := computeHistograms(pixels, copies, colorCacheBits)
    codes := writePixelsHeader(w, histos, isRecursive, colorCacheBits)

    w.Buffer.Grow(codedBitLen(histos, codes) / 8 + 16)

    green, red, blue, alpha, distance := packCodes(codes[0]), packCodes(codes[1]), packCodes(codes[2]), packCodes(codes[3]), packCodes(codes[4])
    red, blue, alpha = red[:256], blue[:256], alpha[:256]

    cache := newColorCache(colorCacheBits)
    out := w.fastWriter()
    i := 0
    for _, chunk := range copies {
        for _, c := range chunk {
            for end := i + int(c.literals); i < end; i++ {
                p := pixels[i]
                if index, ok := cache.add(p); ok && i > 0 {
                    out.writeCode(green[256 + 24 + index])
                    out.flush()
                    continue
                }

                out.writeCode(green[p >> 8 & 0xff])
                out.writeCode(red[p >> 16 & 0xff])
                out.flush()
                out.writeCode(blue[p & 0xff])
                out.writeCode(alpha[p >> 24])
                out.flush()
            }

            if c.length == 0 {
                break
            }

            s, l := prefixEncodeCode(int(c.length))
            out.writeCode(green[256 + s])
            out.writeBits(uint64(l), uint(prefixEncodeBits(s)))
            out.flush()

            s, l = prefixEncodeCode(int(c.distance))
            out.writeCode(distance[s])
            out.flush()
            out.writeBits(uint64(l), uint(prefixEncodeBits(s)))
            out.flush()

            for end := i + int(c.length); i < end; i++ {
                cache.add(pixels[i])
            }
        }
    }
    out.close()
}

// colorCache remembers the last pixel with each hash. It stays empty when it has
// no bits.
type colorCache struct {
    pixels  []uint32
    shift   uint
}

func newColorCache(bits int) colorCache {
    if bits == 0 {
        return colorCache{}
    }
    return colorCache{pixels: make([]uint32, 1 << bits), shift: uint(32 - bits)}
}

// add returns the place of p in the cache, and whether it was there already.
func (c *colorCache) add(p uint32) (int, bool) {
    if len(c.pixels) == 0 {
        return 0, false
    }
    i := int(p * hashMultiplier >> (c.shift & 31))
    found := c.pixels[i] == p
    c.pixels[i] = p
    return i, found
}

// copyRun is a number of pixels that are written one by one, followed by a copy
// of earlier ones. distance is the distance code of the copy. The last run of an
// image has no copy: its length is 0.
type copyRun struct {
    literals, length, distance uint32
}

const (
    // Copies start less than 2^20 (1,048,576) pixels back per WebP specs.
    // 120: reserved margin for offset adjustments.
    //
    // INVARIANT: capping the distance below 2^20 keeps the distance
    // code (dis+120) < 2^20, so prefixEncodeCode returns a prefix
    // <= 39 — exactly the size-40 histos[4] in computeHistograms.
    // Do not loosen this bound without enlarging histos[4].
    copyWindow      = 1 << 20 - 120

    // Limit the maximum match length to 4096 pixels per WebP specs.
    maxCopyLength   = 4096

    copyChunkSize   = 1 << 15
)

// copyFinder holds, for each hash of three pixels, the last place it occurred
// (head), and for each of these places the one before (prev, a ring that is
// larger than the window). Places count from 1.
type copyFinder struct {
    head    [1 << 14]int32
    prev    []int32
}

var copyFinders = sync.Pool{
    New: func() any { return &copyFinder{} },
}

// findCopies splits an image into runs. They come in chunks, so that a large
// image does not make one slice grow over and over.
func findCopies(ctx context.Context, pixels []uint32, width int) ([][]copyRun, error) {
    f := copyFinders.Get().(*copyFinder)
    defer copyFinders.Put(f)

    clear(f.head[:])
    if size := 1 << bits.Len(uint(min(len(pixels), 1 << 20) - 1)); len(f.prev) < size {
        f.prev = make([]int32, size)
    }
    prev := f.prev
    mask := len(prev) - 1

    var copies [][]copyRun
    chunk := make([]copyRun, 0, min(len(pixels) / 3 + 1, copyChunkSize))

    start := 0
    for i := 0; i + 2 < len(pixels); i++ {
        if i & 0xffff == 0 && ctx.Err() != nil {
            return nil, ctx.Err()
        }

        h := hash(pixels[i + 0], 14)
        h ^= hash(pixels[i + 1], 14) * 0x9e3779b9
        h ^= hash(pixels[i + 2], 14) * 0x85ebca6b
        h = h % (1 << 14)

        place := f.head[h]
        prev[i & mask] = place
        f.head[h] = int32(i + 1)

        dis := 0
        streak := 0
        limit := min(len(pixels) - i, maxCopyLength)
        for j := 0; j < 8 && place != 0; j++ {
            cur := int(place) - 1
            if i - cur >= copyWindow {
                break
            }

            if pixels[cur + streak] == pixels[i + streak] {
                a, b := pixels[cur:][:limit], pixels[i:][:limit]
                l := 0
                for l < limit && a[l] == b[l] {
                    l++
                }

                if l > streak {
                    streak = l
                    dis = i - cur
                    if streak == limit {
                        break
                    }
                }
            }

            place = prev[cur & mask]
        }

        // Only use the match if it is at least 3 pixels long per WebP specs.
        if streak >= 3 {
            if len(chunk) == copyChunkSize {
                copies = append(copies, chunk)
                chunk = make([]copyRun, 0, copyChunkSize)
            }
            chunk = append(chunk, copyRun{uint32(i - start), uint32(streak), uint32(distanceCode(dis, width))})
            i += streak - 1
            start = i + 1
        }
    }

    chunk = append(chunk, copyRun{literals: uint32(len(pixels) - start)})
    return append(copies, chunk), nil
}

var distanceCodes = [...]int {
    96,   73,  55,  39,  23,  13,   5,  1,  255, 255, 255, 255, 255, 255, 255, 255,
    101,  78,  58,  42,  26,  16,   8,  2,    0,   3,  9,   17,  27,  43,  59,  79,
    102,  86,  62,  46,  32,  20,  10,  6,    4,   7,  11,  21,  33,  47,  63,  87,
    105,  90,  70,  52,  37,  28,  18,  14,  12,  15,  19,  29,  38,  53,  71,  91,
    110,  99,  82,  66,  48,  35,  30,  24,  22,  25,  31,  36,  49,  67,  83, 100,
    115, 108,  94,  76,  64,  50,  44,  40,  34,  41,  45,  51,  65,  77,  95, 109,
    118, 113, 103,  92,  80,  68,  60,  56,  54,  57,  61,  69,  81,  93, 104, 114,
    119, 116, 111, 106,  97,  88,  84,  74,  72,  75,  85,  89,  98, 107, 112, 117,
}

func distanceCode(dis, width int) int {
    y := dis / width
    x := dis - y * width

    if x <= 8 && y < 8 {
        return distanceCodes[y * 16 + 8 - x] + 1
    } else if x > width - 8 && y < 7 {
        return distanceCodes[(y + 1) * 16 + 8 + (width - x)] + 1
    }
    return dis + 120
}

func prefixEncodeCode(n int) (int, int) {
    if n <= 5 {
        return max(0, n - 1), 0
    }

    shift := bits.Len(uint(n - 1)) - 2
    rem := (n - 1) >> shift // 2 or 3

    return rem + 2 * shift, n - (rem << shift) - 1
}

func prefixEncodeBits(prefix int) int {
    if prefix < 4 {
        return 0
    }

    return (prefix - 2) >> 1
}

// hashMultiplier comes directly from WebP specs!
const hashMultiplier = 0x1e35a7bd

func hash(p uint32, shifts int) uint32 {
    return (p * hashMultiplier) >> (32 - min(shifts, 32))
}

func computeHistograms(pixels []uint32, copies [][]copyRun, colorCacheBits int) [][]int {
    c := 0
    if colorCacheBits > 0 {
        c = 1 << colorCacheBits
    }

    histos := [][]int{
        make([]int, 256 + 24 + c),
        make([]int, 256),
        make([]int, 256),
        make([]int, 256),
        // Distance prefixes 0..39. Size 40 is safe only because copyWindow
        // bounds the prefix to <= 39; keep the two in sync.
        make([]int, 40),
    }
    green, red, blue, alpha := histos[0], histos[1][:256], histos[2][:256], histos[3][:256]

    cache := newColorCache(colorCacheBits)
    i := 0
    for _, chunk := range copies {
        for _, c := range chunk {
            for end := i + int(c.literals); i < end; i++ {
                p := pixels[i]
                if index, ok := cache.add(p); ok && i > 0 {
                    green[256 + 24 + index]++
                    continue
                }

                green[p >> 8 & 0xff]++
                red[p >> 16 & 0xff]++
                blue[p & 0xff]++
                alpha[p >> 24]++
            }

            if c.length == 0 {
                break
            }

            s, _ := prefixEncodeCode(int(c.length))
            green[256 + s]++
            s, _ = prefixEncodeCode(int(c.distance))
            histos[4][s]++

            for end := i + int(c.length); i < end; i++ {
                cache.add(pixels[i])
            }
        }
    }

    return histos
}

// flatten returns the pixels of an image and whether all of them are opaque.
func flatten(img image.Image) ([]uint32, bool) {
    b := img.Bounds()
    w := b.Dx()
    h := b.Dy()
    pixels := make([]uint32, w * h)

    rows := vp8enc.NRGBARows(img)
    opaque := uint32(opaqueBlack)

    for y := 0; y < h; y++ {
        line := rows(y)
        dst := pixels[y * w:][:w]
        for x := range dst {
            p := binary.LittleEndian.Uint32(line[x * 4:])
            opaque &= p
            dst[x] = p & 0xff00ff00 | p >> 16 & 0xff | p & 0xff << 16
        }
    }

    return pixels, opaque == opaqueBlack
}
