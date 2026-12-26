package gowebp

import (
    //------------------------------
    //general
    //------------------------------
    "context"
    //------------------------------
    //errors
    //------------------------------
    //"log"
    "errors"
)

type transform int

const (
    transformPredict        = transform(0)
    transformColor          = transform(1)
    transformSubGreen       = transform(2)
    transformColorIndexing  = transform(3)
)

// Pixels are 0xAARRGGBB, the order in which VP8L defines its color hash.
const opaqueBlack = 0xff000000

func applyPredictTransform(ctx context.Context, pixels []uint32, width, height, tileBits int) (int, int, int, []uint32, error) {
    tileSize := 1 << tileBits
    bw := (width + tileSize - 1) / tileSize
    bh := (height + tileSize - 1) / tileSize

    blocks := make([]uint32, bw * bh)

    // raw holds the row above the current tiles and then the rows of the
    // tiles, as they were before residuals replaced them in pixels.
    raw := make([]uint32, width * (tileSize + 1))
    predicted := make([]uint32, tileSize)
    residuals := make([]uint32, tileSize * tileSize)
    bestResiduals := make([]uint32, tileSize * tileSize)

    // total counts the tiles so far, trial adds one tile with the predictor
    // on trial, and best with the best predictor.
    total, trial, best := &residualCounts{}, &residualCounts{}, &residualCounts{}
    count := 0

    for y := 0; y < bh; y++ {
        if err := ctx.Err(); err != nil {
            return 0, 0, 0, nil, err
        }

        y0 := y << tileBits
        my := min(y0 + tileSize, height)
        copy(raw, raw[len(raw) - width:])
        copy(raw[width:], pixels[y0 * width:my * width])

        for x := 0; x < bw; x++ {
            x0 := x << tileBits
            tw := min(tileSize, width - x0)
            n := tw * (my - y0)

            var bestPredictor int
            var bestEntropy float64
            for i := 0; i < 14; i++ {
                *trial = *total

                for ty := y0; ty < my; ty++ {
                    at := (ty - y0 + 1) * width + x0
                    predictRow(predicted[:tw], raw, width, x0, ty, at, i)
                    trial.add(residuals[(ty - y0) * tw:][:tw], raw[at:], predicted)
                }

                if e := trial.entropy(count + n); i == 0 || e < bestEntropy {
                    bestEntropy = e
                    bestPredictor = i
                    trial, best = best, trial
                    residuals, bestResiduals = bestResiduals, residuals
                }
            }

            for ty := y0; ty < my; ty++ {
                copy(pixels[ty * width + x0:][:tw], bestResiduals[(ty - y0) * tw:])
            }

            total, best = best, total
            count += n
            blocks[y * bw + x] = opaqueBlack | uint32(bestPredictor) << 8
        }
    }

    return tileBits, bw, bh, blocks, nil
}

// residualCounts holds how often each value occurs in red, green, blue and
// alpha, and for each channel the sum of the squares of these counts.
type residualCounts struct {
    histos  [4][256]uint32
    squares [4]uint64
}

// add stores pixels - predicted in residuals and counts the results.
func (c *residualCounts) add(residuals, pixels, predicted []uint32) {
    pixels = pixels[:len(residuals)]
    predicted = predicted[:len(residuals)]

    var r, g, b, a uint64
    for i := range residuals {
        p := subtractPixels(pixels[i], predicted[i])
        residuals[i] = p

        h := &c.histos[0][uint8(p >> 16)]
        r += uint64(*h)
        *h++
        h = &c.histos[1][uint8(p >> 8)]
        g += uint64(*h)
        *h++
        h = &c.histos[2][uint8(p)]
        b += uint64(*h)
        *h++
        h = &c.histos[3][uint8(p >> 24)]
        a += uint64(*h)
        *h++
    }

    // (n + 1)^2 = n^2 + 2n + 1
    n := uint64(len(residuals))
    c.squares[0] += 2 * r + n
    c.squares[1] += 2 * g + n
    c.squares[2] += 2 * b + n
    c.squares[3] += 2 * a + n
}

func (c *residualCounts) entropy(count int) float64 {
    var total float64
    for _, squares := range c.squares {
        total += 1.0 - float64(squares) / (float64(count) * float64(count))
    }
    return total
}

// predictRow fills out with what a predictor makes of the pixels of row y from
// column x on. raw[at] is pixel (x, y), with the pixels before it in place.
func predictRow(out, raw []uint32, width, x, y, at, predictor int) {
    if y == 0 {
        if x == 0 {
            out[0] = opaqueBlack
            out = out[1:]
            at++
        }
        copy(out, raw[at - 1:])
        return
    }

    if x == 0 {
        out[0] = raw[at - width]
        out = out[1:]
        at++
    }

    // The pixel to the top right of the last column is the first one of the
    // row itself, as VP8L wants it.
    n := len(out)
    l := raw[at - 1:][:n]
    tl := raw[at - width - 1:][:n]
    t := raw[at - width:][:n]
    tr := raw[at - width + 1:][:n]

    switch predictor {
    case 0:
        for i := range out {
            out[i] = opaqueBlack
        }
    case 1:
        copy(out, l)
    case 2:
        copy(out, t)
    case 3:
        copy(out, tr)
    case 4:
        copy(out, tl)
    case 5:
        for i := range out {
            out[i] = averagePixels(averagePixels(l[i], tr[i]), t[i])
        }
    case 6:
        for i := range out {
            out[i] = averagePixels(l[i], tl[i])
        }
    case 7:
        for i := range out {
            out[i] = averagePixels(l[i], t[i])
        }
    case 8:
        for i := range out {
            out[i] = averagePixels(tl[i], t[i])
        }
    case 9:
        for i := range out {
            out[i] = averagePixels(t[i], tr[i])
        }
    case 10:
        for i := range out {
            out[i] = averagePixels(averagePixels(l[i], tl[i]), averagePixels(t[i], tr[i]))
        }
    case 11:
        for i := range out {
            // With l + t - tl as the estimate, its Manhattan distance to l is
            // the one between t and tl, and the other way around.
            if pixelDistance(t[i], tl[i]) < pixelDistance(l[i], tl[i]) {
                out[i] = l[i]
            } else {
                out[i] = t[i]
            }
        }
    case 12:
        for i := range out {
            a, b, c := l[i], t[i], tl[i]
            out[i] = clampByte(int32(a >> 24) + int32(b >> 24) - int32(c >> 24)) << 24 |
                clampByte(int32(a >> 16 & 0xff) + int32(b >> 16 & 0xff) - int32(c >> 16 & 0xff)) << 16 |
                clampByte(int32(a >> 8 & 0xff) + int32(b >> 8 & 0xff) - int32(c >> 8 & 0xff)) << 8 |
                clampByte(int32(a & 0xff) + int32(b & 0xff) - int32(c & 0xff))
        }
    case 13:
        for i := range out {
            a, c := averagePixels(l[i], t[i]), tl[i]
            out[i] = extendByte(int32(a >> 24), int32(c >> 24)) << 24 |
                extendByte(int32(a >> 16 & 0xff), int32(c >> 16 & 0xff)) << 16 |
                extendByte(int32(a >> 8 & 0xff), int32(c >> 8 & 0xff)) << 8 |
                extendByte(int32(a & 0xff), int32(c & 0xff))
        }
    }
}

// subtractPixels subtracts each channel modulo 256.
func subtractPixels(a, b uint32) uint32 {
    ag := 0x00ff00ff + (a & 0xff00ff00) - (b & 0xff00ff00)
    rb := 0xff00ff00 + (a & 0x00ff00ff) - (b & 0x00ff00ff)
    return ag & 0xff00ff00 | rb & 0x00ff00ff
}

// averagePixels returns (a + b) / 2 of each channel, rounded down.
func averagePixels(a, b uint32) uint32 {
    return ((a ^ b) & 0xfefefefe) >> 1 + (a & b)
}

func pixelDistance(a, b uint32) int {
    return absDiff(int(a >> 24), int(b >> 24)) + absDiff(int(a >> 16 & 0xff), int(b >> 16 & 0xff)) +
        absDiff(int(a >> 8 & 0xff), int(b >> 8 & 0xff)) + absDiff(int(a & 0xff), int(b & 0xff))
}

func extendByte(average, topLeft int32) uint32 {
    return clampByte(average + (average - topLeft) / 2)
}

func clampByte(v int32) uint32 {
    return uint32(max(min(v, 255), 0))
}

func applyColorTransform(pixels []uint32, width, height int) (int, int, int, []uint32) {
    tileBits := 4
    tileSize := 1 << tileBits
    bw := (width + tileSize - 1) / tileSize
    bh := (height + tileSize - 1) / tileSize

    blocks := make([]uint32, bw * bh)

    //TODO: analyze block and pick best Color transform Element (CTE)
    const (
        redToBlue   = 1
        greenToBlue = 2
        greenToRed  = 3
    )

    for i, p := range pixels {
        r := int(int8(p >> 16))
        g := int(int8(p >> 8))
        b := int(int8(p))

        b -= int(int8((greenToBlue * int16(g)) >> 5))
        b -= int(int8((redToBlue * int16(r)) >> 5))
        r -= int(int8((greenToRed * int16(g)) >> 5))

        pixels[i] = p & 0xff00ff00 | uint32(uint8(r)) << 16 | uint32(uint8(b))
    }

    for i := range blocks {
        blocks[i] = opaqueBlack | redToBlue << 16 | greenToBlue << 8 | greenToRed
    }

    return tileBits, bw, bh, blocks
}

func applySubtractGreenTransform(pixels []uint32) {
    for i, p := range pixels {
        g := p >> 8 & 0xff
        pixels[i] = subtractPixels(p, g << 16 | g)
    }
}

// colorTable numbers up to 256 colors in the order in which they come up.
type colorTable struct {
    colors  []uint32
    slots   [1024]uint16 // number of the color + 1
}

// number returns -1 for the 257th color.
func (t *colorTable) number(p uint32) int {
    for h := hash(p, 10); ; h = (h + 1) % 1024 {
        n := int(t.slots[h])
        if n == 0 {
            if len(t.colors) == 256 {
                return -1
            }
            t.colors = append(t.colors, p)
            t.slots[h] = uint16(len(t.colors))
            return len(t.colors) - 1
        }
        if t.colors[n - 1] == p {
            return n - 1
        }
    }
}

// applyPaletteTransform replaces the pixels, in place, by the packed numbers of
// their colors. It returns the palette and the new width.
func applyPaletteTransform(pixels []uint32, width, height int) ([]uint32, int, error) {
    table := &colorTable{}
    for i, p := range pixels {
        if i > 0 && p == pixels[i - 1] {
            continue
        }
        if table.number(p) < 0 {
            return nil, 0, errors.New("palette exceeds 256 colors")
        }
    }
    pal := table.colors

    size := 1
    if len(pal) <= 2 {
        size = 8
    } else if len(pal) <= 4 {
        size = 4
    } else if len(pal) <= 16 {
        size = 2
    }

    pw := (width + size - 1) / size

    for y := 0; y < height; y++ {
        for x := 0; x < pw; x++ {
            pack := 0
            for i := 0; i < size; i++ {
                px := x * size + i
                if px >= width {
                    break
                }

                pack |= table.number(pixels[y * width + px]) << (i * (8 / size))
            }

            pixels[y * pw + x] = opaqueBlack | uint32(pack) << 8
        }
    }

    for i := len(pal) - 1; i > 0; i-- {
        pal[i] = subtractPixels(pal[i], pal[i - 1])
    }

    return pal, pw, nil
}
