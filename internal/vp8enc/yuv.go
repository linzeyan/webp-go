package vp8enc

import (
	"image"
	"image/draw"
)

// Frame is a macroblock-aligned YCbCr 4:2:0 image in planar layout.
//
// The display size is (Width, Height) in pixels. The allocated planes are
// padded up to the next multiple of 16 (luma) or 8 (chroma) so macroblock
// loops can read uniformly. Edge rows/columns are filled by replicating
// the last valid pixel, matching libwebp's padding policy.
type Frame struct {
	Width, Height int
	MBWidth       int // ceil(Width/16)
	MBHeight      int // ceil(Height/16)

	Y  []byte // YStride * MBHeight*16
	Cb []byte // UVStride * MBHeight*8
	Cr []byte // UVStride * MBHeight*8

	YStride  int // == MBWidth*16
	UVStride int // == MBWidth*8
}

// NewFrame allocates a Frame with zeroed planes sized for (w, h) display
// dimensions. The planes are MB-aligned.
func NewFrame(w, h int) *Frame {
	mbW := (w + 15) >> 4
	mbH := (h + 15) >> 4
	f := &Frame{
		Width:    w,
		Height:   h,
		MBWidth:  mbW,
		MBHeight: mbH,
		YStride:  mbW * 16,
		UVStride: mbW * 8,
	}
	f.Y = make([]byte, f.YStride*mbH*16)
	f.Cb = make([]byte, f.UVStride*mbH*8)
	f.Cr = make([]byte, f.UVStride*mbH*8)
	return f
}

// RGBAToFrame converts an image.Image to a macroblock-aligned 4:2:0 YCbCr
// Frame using BT.601 fixed-point coefficients (matching RFC 6386 and
// libwebp's picture_csp_enc.c). Padding pixels beyond (Width, Height)
// replicate the nearest edge pixel.
//
// Alpha is ignored here; ALPH chunk handling is the caller's responsibility.
func RGBAToFrame(img image.Image) *Frame {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	frame := NewFrame(w, h)
	rows := NRGBARows(img)

	// Two rows of the image, padded to whole macroblocks.
	var pair [2][]byte
	for k := range pair {
		pair[k] = make([]byte, frame.YStride*4)
	}

	for cy := 0; cy < frame.MBHeight*8; cy++ {
		for k, row := range pair {
			y := cy*2 + k
			copy(row, rows(min(y, h-1)))
			for x := w * 4; x < len(row); x += 4 {
				copy(row[x:x+4], row[x-4:x])
			}

			luma := frame.Y[y*frame.YStride:][:frame.YStride]
			for x := range luma {
				p := row[x*4:][:3]
				r, g, bl := int32(p[0]), int32(p[1]), int32(p[2])
				// Y = (66R + 129G + 25B + 128) >> 8 + 16
				luma[x] = byte(clampInt32((66*r+129*g+25*bl+128)>>8+16, 0, 255))
			}
		}

		// Chroma: 2x2 averaged.
		cbRow := frame.Cb[cy*frame.UVStride:][:frame.UVStride]
		crRow := frame.Cr[cy*frame.UVStride:][:frame.UVStride]
		for cx := range cbRow {
			p, q := pair[0][cx*8:][:7], pair[1][cx*8:][:7]
			r := (int32(p[0]) + int32(p[4]) + int32(q[0]) + int32(q[4]) + 2) >> 2
			g := (int32(p[1]) + int32(p[5]) + int32(q[1]) + int32(q[5]) + 2) >> 2
			bl := (int32(p[2]) + int32(p[6]) + int32(q[2]) + int32(q[6]) + 2) >> 2
			// Cb = (-38R - 74G + 112B + 128) >> 8 + 128
			// Cr = (112R - 94G - 18B + 128) >> 8 + 128
			cbRow[cx] = byte(clampInt32((-38*r-74*g+112*bl+128)>>8+128, 0, 255))
			crRow[cx] = byte(clampInt32((112*r-94*g-18*bl+128)>>8+128, 0, 255))
		}
	}

	return frame
}

// NRGBARows returns a function that gives the bytes of row y, counted from the
// top of img, as in image.NRGBA. They are valid until its next call.
func NRGBARows(img image.Image) func(y int) []byte {
	b := img.Bounds()
	if src, ok := img.(*image.NRGBA); ok {
		return func(y int) []byte {
			return src.Pix[src.PixOffset(b.Min.X, b.Min.Y+y):][:b.Dx()*4]
		}
	}

	row := image.NewNRGBA(image.Rect(0, 0, b.Dx(), 1))
	return func(y int) []byte {
		draw.Draw(row, row.Rect, img, image.Pt(b.Min.X, b.Min.Y+y), draw.Src)
		return row.Pix
	}
}

// ExtractAlpha returns the 8-bit alpha plane for img, sized exactly (w, h)
// — no MB padding. Returns nil if the image has no alpha channel or is
// fully opaque. Used by the ALPH chunk encoder.
func ExtractAlpha(img image.Image) []byte {
	if o, ok := img.(interface{ Opaque() bool }); ok && o.Opaque() {
		return nil
	}

	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	rows := NRGBARows(img)
	out := make([]byte, w*h)
	fullyOpaque := true
	for y := 0; y < h; y++ {
		row := rows(y)
		for x := range out[y*w:][:w] {
			a := row[x*4+3]
			if a != 0xff {
				fullyOpaque = false
			}
			out[y*w+x] = a
		}
	}
	if fullyOpaque {
		return nil
	}
	return out
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func clampInt32(v, lo, hi int32) int32 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
