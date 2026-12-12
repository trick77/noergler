package visual

import (
	"bytes"
	"encoding/binary"
	"errors"
	"hash/crc32"
	"image"
	"image/color"
	"image/png"
	"testing"
)

func pngOf(t *testing.T, w, h int, paint func(*image.RGBA)) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for i := range img.Pix {
		img.Pix[i] = 255
	}
	if paint != nil {
		paint(img)
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func size(t *testing.T, b []byte) image.Point {
	t.Helper()
	cfg, err := png.DecodeConfig(bytes.NewReader(b))
	if err != nil {
		t.Fatal(err)
	}
	return image.Pt(cfg.Width, cfg.Height)
}

func TestIdenticalPixelsSendNothing(t *testing.T) {
	a := pngOf(t, 100, 80, nil)
	// Re-encoded at another compression level: other bytes, same pixels.
	img, _ := png.Decode(bytes.NewReader(a))
	var buf bytes.Buffer
	_ = (&png.Encoder{CompressionLevel: png.BestCompression}).Encode(&buf, img)

	res, err := Compare(a, buf.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	if !res.Identical || res.Before != nil || res.After != nil {
		t.Fatalf("want identical with nothing to send, got %+v", res)
	}
}

func TestOnePixelIsCroppedWithContext(t *testing.T) {
	before := pngOf(t, 600, 400, nil)
	after := pngOf(t, 600, 400, func(img *image.RGBA) { img.Set(300, 200, color.RGBA{0, 0, 0, 255}) })

	res, err := Compare(before, after)
	if err != nil {
		t.Fatal(err)
	}
	if res.Identical || !res.Cropped {
		t.Fatalf("want a crop, got identical=%v cropped=%v", res.Identical, res.Cropped)
	}
	// Grown to the minimum crop, not cut to the one pixel.
	if got := size(t, res.After); got != image.Pt(minCrop, minCrop) {
		t.Errorf("after crop = %v, want %dx%d", got, minCrop, minCrop)
	}
	if size(t, res.Before) != size(t, res.After) {
		t.Errorf("before and after crops differ in size")
	}
	if res.Tokens <= 0 {
		t.Errorf("tokens = %d, want an estimate", res.Tokens)
	}
}

func TestCropAtTheEdgeStaysInside(t *testing.T) {
	before := pngOf(t, 300, 200, nil)
	after := pngOf(t, 300, 200, func(img *image.RGBA) { img.Set(0, 0, color.RGBA{0, 0, 0, 255}) })
	res, err := Compare(before, after)
	if err != nil {
		t.Fatal(err)
	}
	if got := size(t, res.After); got != image.Pt(256, 200) {
		t.Errorf("edge crop = %v, want 256x200", got)
	}
}

func TestResizedScreenshotIsSentWholeAndDownscaled(t *testing.T) {
	before := pngOf(t, 1536, 300, nil)
	after := pngOf(t, 2048, 100, nil)
	res, err := Compare(before, after)
	if err != nil {
		t.Fatal(err)
	}
	if res.Cropped {
		t.Error("a size change cannot be cropped")
	}
	if got := size(t, res.After); got != image.Pt(1024, 50) {
		t.Errorf("after = %v, want 1024x50", got)
	}
	if got := size(t, res.Before); got != image.Pt(1024, 200) {
		t.Errorf("before = %v, want 1024x200", got)
	}
}

func TestAddedScreenshotHasNoBefore(t *testing.T) {
	res, err := Compare(nil, pngOf(t, 50, 50, nil))
	if err != nil {
		t.Fatal(err)
	}
	if res.Before != nil || res.After == nil {
		t.Fatalf("added: want after only, got before=%v after=%v", res.Before != nil, res.After != nil)
	}
}

// Only the header of a 5000x4000 PNG, no pixel data: the size check must
// refuse it from the header, before any decode (a real one is an 80 MB
// image to build, slow under -race).
func TestHugeImageIsRefusedBeforeDecoding(t *testing.T) {
	ihdr := []byte("IHDR")
	ihdr = binary.BigEndian.AppendUint32(ihdr, 5000)
	ihdr = binary.BigEndian.AppendUint32(ihdr, 4000)
	ihdr = append(ihdr, 8, 2, 0, 0, 0) // 8-bit RGB
	big := append([]byte("\x89PNG\r\n\x1a\n"), 0, 0, 0, 13)
	big = append(big, ihdr...)
	big = binary.BigEndian.AppendUint32(big, crc32.ChecksumIEEE(ihdr))
	if _, err := Compare(nil, big); !errors.Is(err, ErrTooLarge) {
		t.Fatalf("err = %v, want ErrTooLarge", err)
	}
}
