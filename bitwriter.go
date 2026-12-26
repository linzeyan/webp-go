package gowebp

import (
    //------------------------------
    //general
    //------------------------------
    "bytes"
    "encoding/binary"
    "math/bits"
)

type bitWriter struct {
    Buffer          *bytes.Buffer
    BitBuffer       uint64
    BitBufferSize   int
}

func (w *bitWriter) writeBits(value uint64, n int) {
    if n < 0 || n > 64 {
        panic("Invalid bit count: must be between 1 and 64")
    }

    if value >= (1 << n) {
        panic("too many bits for the given value")
    }
    
    w.BitBuffer |= (value << w.BitBufferSize)
    w.BitBufferSize += n
    w.writeThrough()
}

func (w *bitWriter) writeBytes(values []byte) {
    for _, v := range values {
        w.writeBits(uint64(v), 8)
    }
}

func (w *bitWriter) writeCode(code huffmanCode) {
    if code.Depth <= 0 {
        return
    }

    value := uint64(code.Bits)
    reversed := uint64(0)
    for i := 0; i < code.Depth; i++ {
        reversed = (reversed << 1) | (value & 1)
        value >>= 1
    }

    w.writeBits(reversed, code.Depth)
}

func (w *bitWriter) alignByte() {
    w.BitBufferSize = (w.BitBufferSize + 7) &^ 7
    w.writeThrough()
}

func (w *bitWriter) writeThrough() {
    for w.BitBufferSize >= 8 {
        w.Buffer.WriteByte(byte(w.BitBuffer & 0xFF))
        w.BitBuffer >>= 8
        w.BitBufferSize -= 8
    }
}

func (w *bitWriter) bitLen() int {
    return w.Buffer.Len() * 8 + w.BitBufferSize
}

// fastWriter writes the codes of pixels. At most 32 bits may be added between two
// calls of flush, and close has to be called at the end.
type fastWriter struct {
    w       *bitWriter
    buffer  []byte
    bits    uint64
    size    uint
}

func (w *bitWriter) fastWriter() fastWriter {
    return fastWriter{w: w, buffer: w.Buffer.AvailableBuffer(), bits: w.BitBuffer, size: uint(w.BitBufferSize)}
}

// writeCode takes a code from packCodes.
func (f *fastWriter) writeCode(code uint32) {
    f.writeBits(uint64(code & 0xffff), uint(code >> 16))
}

func (f *fastWriter) writeBits(value uint64, n uint) {
    f.bits |= value << (f.size & 63)
    f.size += n
}

func (f *fastWriter) flush() {
    if f.size >= 32 {
        f.buffer = binary.LittleEndian.AppendUint32(f.buffer, uint32(f.bits))
        f.bits >>= 32
        f.size -= 32
    }
}

func (f *fastWriter) close() {
    f.w.Buffer.Write(f.buffer)
    f.w.BitBuffer = f.bits
    f.w.BitBufferSize = int(f.size)
    f.w.writeThrough()
}

// packCodes returns, for each symbol, the bits of its code in the order in which
// they are written, and their number << 16.
func packCodes(codes []huffmanCode) []uint32 {
    packed := make([]uint32, len(codes))
    for i, c := range codes {
        if c.Depth > 0 {
            packed[i] = uint32(bits.Reverse16(uint16(c.Bits)) >> (16 - c.Depth)) | uint32(c.Depth) << 16
        }
    }
    return packed
}
