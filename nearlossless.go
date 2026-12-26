package gowebp

// applyNearLossless reduces the precision of R/G/B in smooth regions of an
// image, in place, trading a small bounded error for better compressibility. It
// is a preprocessing pass for the lossless (VP8L) encoder.
//
// bits is the maximum number of low bits that may be dropped. A channel value
// is discretized only where the pixel is interior and all four of its 4-
// neighbors are within 2^bits of it in that channel, so edges keep full
// precision and no banding is introduced beyond the bounded step. The alpha
// channel is always left exact (otherwise a uniformly opaque image would drift
// to A=254). bits <= 0 is a no-op.
//
// The resulting per-channel error to the original is at most 2^bits - 1 (and
// 2^(bits-1) away from clamping boundaries); the decode stays exact relative to
// the discretized pixels, so the output is still a valid lossless WebP of the
// preprocessed image.
func applyNearLossless(pixels []uint32, width, height, bits int) {
    if bits <= 0 {
        return
    }

    if width < 3 || height < 3 {
        return // no interior pixels to touch
    }

    // Read neighbor values from unmodified rows so discretization of one
    // pixel cannot feed into the smoothness test of the next.
    above := make([]uint32, width)
    row := make([]uint32, width)
    copy(above, pixels)

    thr := 1 << bits

    for y := 1; y < height-1; y++ {
        out := pixels[y*width:][:width]
        below := pixels[(y+1)*width:][:width]
        copy(row, out)

        for x := 1; x < width-1; x++ {
            for shift := 0; shift < 24; shift += 8 { // B, G, R only; alpha kept exact
                v := int(row[x] >> shift & 0xff)
                l := int(row[x-1] >> shift & 0xff)
                r := int(row[x+1] >> shift & 0xff)
                t := int(above[x] >> shift & 0xff)
                d := int(below[x] >> shift & 0xff)
                if absDiff(v, l) < thr && absDiff(v, r) < thr &&
                    absDiff(v, t) < thr && absDiff(v, d) < thr {
                    out[x] = out[x]&^(0xff<<shift) | uint32(discretizeChannel(uint8(v), bits))<<shift
                }
            }
        }

        above, row = row, above
    }
}

func absDiff(a, b int) int {
    return max(a-b, b-a)
}

// discretizeChannel rounds v to the nearest multiple of 2^bits, clamped to
// [0, 255]. The error is at most 2^(bits-1), or up to 2^bits-1 next to the 255
// boundary where the nearest multiple would overflow.
func discretizeChannel(v uint8, bits int) uint8 {
    mask := (1 << bits) - 1
    n := (int(v) + (1 << (bits - 1))) &^ mask
    if n > 0xff {
        n = 0xff &^ mask
    }
    return uint8(n)
}
