// SPDX-License-Identifier: Apache-2.0

// Package media decides what Voicy will transcribe and prepares it for
// Deepgram. Telegram hands over five kinds of attachment; a voice message and
// an mp3 can go to Deepgram untouched, while a video or a large recording is
// worth reducing to a small mono audio track first. Deepgram recommends
// exactly that for large video, and it is also what keeps a 400 MB upload from
// crossing the network twice.
package media

import (
	"bufio"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/asterfield-dev/voicy/internal/dpdfnet"
)

// Kinds of Telegram attachment Voicy understands.
const (
	KindVoice     = "voice"
	KindVideoNote = "video_note"
	KindAudio     = "audio"
	KindVideo     = "video"
	KindDocument  = "document"
)

// ImplicitKinds are transcribed in a direct chat without being asked. They are
// the ones a person sends *as speech*; a document or a video is answered only
// on an explicit /v, so Voicy never spends a Deepgram call on a file that was
// shared for some other reason.
func Implicit(kind string) bool {
	return kind == KindVoice || kind == KindVideoNote || kind == KindAudio
}

// audioExtensions and videoExtensions gate documents, which Telegram uses for
// anything a client did not recognize — including a photo album, a PDF or a zip.
var audioExtensions = map[string]bool{
	".mp3": true, ".m4a": true, ".aac": true, ".wav": true, ".flac": true,
	".ogg": true, ".oga": true, ".opus": true, ".wma": true, ".amr": true,
	".aiff": true, ".aif": true, ".caf": true, ".mka": true, ".weba": true,
}

var videoExtensions = map[string]bool{
	".mp4": true, ".m4v": true, ".mov": true, ".mkv": true, ".webm": true,
	".avi": true, ".wmv": true, ".flv": true, ".mpg": true, ".mpeg": true,
	".3gp": true, ".ts": true, ".ogv": true,
}

// Transcribable reports whether an attachment plausibly carries speech, and
// whether it is video. A wrong yes costs one Deepgram call that returns
// nothing; a wrong no makes Voicy look broken, so an unknown document with an
// audio-looking name is accepted.
func Transcribable(kind, mimeType, fileName string) (ok bool, isVideo bool) {
	switch kind {
	case KindVoice, KindAudio:
		return true, false
	case KindVideoNote, KindVideo:
		return true, true
	case KindDocument:
		mime := strings.ToLower(strings.TrimSpace(mimeType))
		switch {
		case strings.HasPrefix(mime, "audio/"):
			return true, false
		case strings.HasPrefix(mime, "video/"):
			return true, true
		}
		ext := strings.ToLower(filepath.Ext(fileName))
		if audioExtensions[ext] {
			return true, false
		}
		if videoExtensions[ext] {
			return true, true
		}
		return false, false
	}
	return false, false
}

// ContentType is what Deepgram is told the bytes are. Telegram's own mime type
// is used when it looks sane, otherwise the kind decides.
func ContentType(kind, mimeType, fileName string) string {
	if mime := strings.ToLower(strings.TrimSpace(mimeType)); strings.HasPrefix(mime, "audio/") || strings.HasPrefix(mime, "video/") {
		return mime
	}
	switch kind {
	case KindVideoNote, KindVideo:
		return "video/mp4"
	case KindVoice:
		return "audio/ogg"
	}
	switch strings.ToLower(filepath.Ext(fileName)) {
	case ".mp3":
		return "audio/mpeg"
	case ".m4a", ".aac":
		return "audio/mp4"
	case ".wav":
		return "audio/wav"
	case ".flac":
		return "audio/flac"
	case ".mp4", ".m4v", ".mov":
		return "video/mp4"
	case ".webm":
		return "video/webm"
	}
	return "audio/ogg"
}

// ExtractedContentType is what ffmpeg produces.
const ExtractedContentType = "audio/ogg"

// DenoisedContentType is what the denoising ffmpeg run produces.
const DenoisedContentType = "audio/wav"

// DenoiseFilters are the denoisers Voicy can retry with. afftdn is an ffmpeg
// filter and needs nothing beyond the ffmpeg in the image; dpdfnet is Ceva's
// DPDFNet speech-enhancement network run in pure Go (internal/dpdfnet) on
// audio ffmpeg decodes, and needs its ONNX model file. docs/denoising.md has
// the measurements: dpdfnet recovers speech from non-stationary noise
// (voices, traffic) where afftdn only handles steady hiss.
var DenoiseFilters = map[string]bool{
	"afftdn":  true,
	"dpdfnet": true,
}

// denoiseVariants fork the transcript cache per denoiser: a recording
// transcribed with a retry available can come out differently than without
// one, and differently again with another denoiser, so the cache key must
// say which, exactly as it does for a named language.
var denoiseVariants = map[string]string{
	"afftdn":  "-dn1",
	"dpdfnet": "-dpd1",
}

// MaxDenoiseSeconds bounds the recordings a retry is attempted on. DPDFNet
// runs at about 0.3x real time on one core, and every retry is a second
// Deepgram run; past ten minutes neither is worth spending on one message.
const MaxDenoiseSeconds = 600

// Extractor turns an arbitrary media file into a small mono Opus track, and
// cleans a recording for the denoising retry.
type Extractor struct {
	binary        string
	denoiseFilter string
	model         *dpdfnet.Model
}

// NewExtractor returns an extractor, or nil when no ffmpeg binary is
// configured or present. A nil extractor is usable: Needed reports false and
// files are sent to Deepgram untouched.
func NewExtractor(binary string) *Extractor {
	if binary == "" {
		return nil
	}
	if _, err := exec.LookPath(binary); err != nil {
		return nil
	}
	return &Extractor{binary: binary}
}

func (e *Extractor) Available() bool { return e != nil && e.binary != "" }

// SetDenoiseFilter picks a denoiser that needs no model: afftdn, or "" /
// "off" to disable the retry.
func (e *Extractor) SetDenoiseFilter(name string) error { return e.SetDenoiser(name, nil) }

// SetDenoiser picks the denoiser a Denoise run applies. dpdfnet needs its
// loaded model; the others ignore it.
func (e *Extractor) SetDenoiser(name string, model *dpdfnet.Model) error {
	name = strings.ToLower(strings.TrimSpace(name))
	canonical := name
	switch {
	case name == "" || name == "off":
		canonical = ""
	case !DenoiseFilters[name]:
		return fmt.Errorf("unsupported denoise filter %q: use afftdn, dpdfnet or off", name)
	case name == "dpdfnet" && model == nil:
		return fmt.Errorf("denoise filter dpdfnet needs its model")
	}
	if e != nil {
		e.denoiseFilter = canonical
		e.model = nil
		if canonical == "dpdfnet" {
			e.model = model
		}
	}
	return nil
}

// DenoiseEnabled reports whether a denoising filter is configured on a
// usable extractor.
func (e *Extractor) DenoiseEnabled() bool { return e.Available() && e.denoiseFilter != "" }

// DenoiseFilter names the configured filter, or "" when denoising is off.
func (e *Extractor) DenoiseFilter() string {
	if e == nil {
		return ""
	}
	return e.denoiseFilter
}

// DenoiseVariantSuffix is what the cache variant gains while denoising is
// enabled, or "" when it is not.
func (e *Extractor) DenoiseVariantSuffix() string {
	if !e.DenoiseEnabled() {
		return ""
	}
	return denoiseVariants[e.denoiseFilter]
}

// Needed reports whether extracting is worth an ffmpeg run. Video always is:
// the sound track is a rounding error next to the pictures. Audio only is once
// the file is big enough that re-encoding saves more than it costs.
func (e *Extractor) Needed(isVideo bool, size, extractAbove int64) bool {
	if !e.Available() {
		return false
	}
	return isVideo || (extractAbove > 0 && size > extractAbove)
}

// Extract writes a 16 kHz mono Opus track next to the source and returns its
// path. Speech recognition gains nothing from stereo or a high sample rate, so
// this is both smaller and no less accurate.
func (e *Extractor) Extract(ctx context.Context, src string) (string, error) {
	if !e.Available() {
		return "", fmt.Errorf("no ffmpeg available")
	}
	dst := strings.TrimSuffix(src, filepath.Ext(src)) + ".extracted.ogg"
	if err := e.run(ctx, dst,
		"-i", src,
		"-vn", "-map", "0:a:0",
		"-ac", "1", "-ar", "16000",
		"-c:a", "libopus", "-b:a", "24k",
		"-f", "ogg", dst,
	); err != nil {
		return "", err
	}
	if info, err := os.Stat(dst); err != nil || info.Size() == 0 {
		_ = os.Remove(dst)
		return "", fmt.Errorf("ffmpeg produced no audio track")
	}
	return dst, nil
}

// Denoise writes a 16 kHz mono WAV of src cleaned by the configured
// denoiser next to the source and returns its path. The caller owns that
// file and removes it. Denoising is a retry path, not a gate: a recording
// whose first transcription was fine never reaches this.
func (e *Extractor) Denoise(ctx context.Context, src string) (string, error) {
	if !e.Available() {
		return "", fmt.Errorf("no ffmpeg available")
	}
	if e.denoiseFilter == "" {
		return "", fmt.Errorf("denoising is disabled")
	}
	dst := strings.TrimSuffix(src, filepath.Ext(src)) + ".denoised.wav"
	if e.denoiseFilter == "dpdfnet" {
		if err := e.denoiseDPDFNet(ctx, src, dst); err != nil {
			_ = os.Remove(dst)
			return "", err
		}
		return dst, nil
	}
	if err := e.run(ctx, dst,
		"-i", src,
		"-vn", "-af", e.denoiseFilter,
		"-ac", "1", "-ar", "16000",
		"-f", "wav", "-c:a", "pcm_s16le", dst,
	); err != nil {
		return "", err
	}
	if info, err := os.Stat(dst); err != nil || info.Size() == 0 {
		_ = os.Remove(dst)
		return "", fmt.Errorf("ffmpeg denoise produced no audio")
	}
	return dst, nil
}

// denoiseDPDFNet streams src through ffmpeg into the DPDFNet model 10 ms at
// a time and writes the cleaned audio as a 16-bit WAV to dst. Nothing holds
// the whole recording, so memory stays flat however long it is.
func (e *Extractor) denoiseDPDFNet(ctx context.Context, src, dst string) error {
	if e.model == nil {
		return fmt.Errorf("dpdfnet model not loaded")
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	cmd := exec.CommandContext(ctx, e.binary,
		"-nostdin", "-loglevel", "error",
		"-i", src,
		"-vn", "-ac", "1", "-ar", strconv.Itoa(dpdfnet.SampleRate),
		"-t", strconv.Itoa(MaxDenoiseSeconds),
		"-f", "s16le", "-c:a", "pcm_s16le", "pipe:1",
	)
	var stderr strings.Builder
	cmd.Stderr = &stderr
	pipe, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	if err := cmd.Start(); err != nil {
		return err
	}
	samples, procErr := e.streamDPDFNet(ctx, bufio.NewReaderSize(pipe, 64<<10), dst)
	if procErr != nil {
		cancel()
	}
	waitErr := cmd.Wait()
	if procErr != nil {
		return procErr
	}
	if waitErr != nil {
		return ffmpegError(waitErr, stderr.String())
	}
	if samples < dpdfnet.SampleRate/10 {
		return fmt.Errorf("dpdfnet: decoded only %d samples", samples)
	}
	return nil
}

// streamDPDFNet reads s16le PCM from r, cleans it hop by hop and writes a
// WAV to dst, returning how many samples it wrote. A trailing partial hop
// is dropped, as the reference runner does.
func (e *Extractor) streamDPDFNet(ctx context.Context, r io.Reader, dst string) (int, error) {
	f, err := os.OpenFile(dst, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o600)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	w := bufio.NewWriterSize(f, 64<<10)
	if _, err := w.Write(make([]byte, wavHeaderSize)); err != nil {
		return 0, err
	}
	stream := e.model.NewStream()
	raw := make([]byte, 2*dpdfnet.HopSamples)
	in := make([]float32, dpdfnet.HopSamples)
	out := make([]float32, dpdfnet.HopSamples)
	enc := make([]byte, 2*dpdfnet.HopSamples)
	samples := 0
	for hops := 0; ; hops++ {
		if hops%100 == 0 {
			if err := ctx.Err(); err != nil {
				return samples, err
			}
		}
		if _, err := io.ReadFull(r, raw); err != nil {
			if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
				break
			}
			return samples, err
		}
		for i := range in {
			in[i] = float32(int16(binary.LittleEndian.Uint16(raw[2*i:]))) / 32768
		}
		if err := stream.Process(in, out); err != nil {
			return samples, err
		}
		for i, v := range out {
			binary.LittleEndian.PutUint16(enc[2*i:], uint16(pcm16(v)))
		}
		if _, err := w.Write(enc); err != nil {
			return samples, err
		}
		samples += len(out)
	}
	if err := w.Flush(); err != nil {
		return samples, err
	}
	if _, err := f.WriteAt(wavHeader(samples, dpdfnet.SampleRate), 0); err != nil {
		return samples, err
	}
	return samples, f.Close()
}

const wavHeaderSize = 44

// wavHeader describes mono 16-bit PCM of the given length.
func wavHeader(samples, rate int) []byte {
	h := make([]byte, wavHeaderSize)
	le := binary.LittleEndian
	copy(h[0:], "RIFF")
	le.PutUint32(h[4:], uint32(36+2*samples))
	copy(h[8:], "WAVEfmt ")
	le.PutUint32(h[16:], 16)
	le.PutUint16(h[20:], 1) // PCM
	le.PutUint16(h[22:], 1) // mono
	le.PutUint32(h[24:], uint32(rate))
	le.PutUint32(h[28:], uint32(rate*2))
	le.PutUint16(h[32:], 2)
	le.PutUint16(h[34:], 16)
	copy(h[36:], "data")
	le.PutUint32(h[40:], uint32(2*samples))
	return h
}

// pcm16 converts a sample in [-1, 1] to 16 bits, clipping what lies outside.
func pcm16(v float32) int16 {
	s := math.Round(float64(v) * 32768)
	return int16(max(-32768, min(32767, s)))
}

// run executes ffmpeg with args, removing dst on failure so a half-written
// file is never mistaken for audio, and bounds the error text the way the
// logs expect: one line, no paths worth redacting beyond that.
func (e *Extractor) run(ctx context.Context, dst string, args ...string) error {
	full := append([]string{"-nostdin", "-loglevel", "error", "-y"}, args...)
	cmd := exec.CommandContext(ctx, e.binary, full...)
	var stderr strings.Builder
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		_ = os.Remove(dst)
		return ffmpegError(err, stderr.String())
	}
	return nil
}

// ffmpegError bounds ffmpeg's stderr to one short line for the logs.
func ffmpegError(err error, stderr string) error {
	detail := strings.TrimSpace(stderr)
	if len(detail) > 200 {
		detail = detail[:200]
	}
	if detail == "" {
		return fmt.Errorf("ffmpeg failed: %w", err)
	}
	return fmt.Errorf("ffmpeg failed: %s", strings.Join(strings.Fields(detail), " "))
}
