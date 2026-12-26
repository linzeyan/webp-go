package gowebp

import (
    "bytes"
    "image"
    "sync/atomic"
    "testing"
)

type countedFrame struct {
    image.Image
    loads *atomic.Int32
}

func (f countedFrame) Load() image.Image {
    f.loads.Add(1)
    return f.Image
}

// TestEncodeAllLoadsEachFrameOnce proves that frames which are made on demand
// give the same file, and that none of them has to be made twice.
func TestEncodeAllLoadsEachFrameOnce(t *testing.T) {
    const n = 12
    ready := &Animation{Durations: make([]uint, n), Disposals: make([]uint, n)}
    lazy := &Animation{Durations: make([]uint, n), Disposals: make([]uint, n)}
    loads := make([]atomic.Int32, n)
    for i := range n {
        img := generateTestImageNRGBA(32, 24, float64(i + 1) / n, i % 2 == 0)
        ready.Images = append(ready.Images, img)
        lazy.Images = append(lazy.Images, countedFrame{img, &loads[i]})
    }

    for _, o := range []*Options{nil, {Lossy: true, Quality: 60}} {
        var want, got bytes.Buffer
        if err := EncodeAll(&want, ready, o); err != nil {
            t.Fatal(err)
        }
        if err := EncodeAll(&got, lazy, o); err != nil {
            t.Fatal(err)
        }
        if !bytes.Equal(got.Bytes(), want.Bytes()) {
            t.Errorf("%+v: frames made on demand give another file", o)
        }
        for i := range loads {
            if c := loads[i].Swap(0); c != 1 {
                t.Errorf("%+v: frame %d was loaded %d times, want once", o, i, c)
            }
        }
    }
}
