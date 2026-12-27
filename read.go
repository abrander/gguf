package gguf

import (
	"bufio"
	"encoding/binary"
	"io"
	"unsafe"
)

// read reads a value of type T from a binary stream. From a bufio.Reader,
// like the header's, the value is decoded in its buffer, as binary.Read
// would allocate for each.
func read[T Number](r io.Reader, byteorder binary.ByteOrder) (T, error) {
	var v T

	br, ok := r.(*bufio.Reader)
	if !ok {
		err := binary.Read(r, byteorder, &v)

		return v, err
	}

	n := int(unsafe.Sizeof(v))

	b, err := br.Peek(n)
	if err != nil {
		// As binary.Read reports it.
		if len(b) > 0 && err == io.EOF {
			err = io.ErrUnexpectedEOF
		}

		return v, err
	}

	// T is a number of n bytes, so its bits are those of the unsigned
	// integer of its size.
	p := unsafe.Pointer(&v)

	switch n {
	case 1:
		*(*uint8)(p) = b[0]
	case 2:
		*(*uint16)(p) = byteorder.Uint16(b)
	case 4:
		*(*uint32)(p) = byteorder.Uint32(b)
	case 8:
		*(*uint64)(p) = byteorder.Uint64(b)
	}

	_, err = br.Discard(n)

	return v, err
}

// readCast reads a value of type T from a binary stream and casts it to type C.
func readCast[T, C Number](r io.Reader, byteorder binary.ByteOrder) (C, error) {
	v, err := read[T](r, byteorder)

	return C(v), err
}
