package jabcode

import (
	"image"

	"github.com/srlehn/jabcode/internal/decode"
	"github.com/srlehn/jabcode/internal/read"
)

// MessageControlKind identifies a structured message control that is not a
// literal byte in Message.Data. It is the decoder's own type, so a decoded
// message reaches the caller without conversion.
type MessageControlKind = decode.MessageControlKind

const (
	MessageControlECI           = decode.MessageControlECI
	MessageControlFNC1Start     = decode.MessageControlFNC1Start
	MessageControlFNC1Separator = decode.MessageControlFNC1Separator
	MessageControlFNC1End       = decode.MessageControlFNC1End
	MessageControlISO15434Start = decode.MessageControlISO15434Start
	MessageControlISO15434End   = decode.MessageControlISO15434End
)

// MessageControl records a control at an offset in Message.Data: Kind, Offset
// and Assignment, which is set only for MessageControlECI. A FNC1 separator's
// offset points at the GS byte inserted into Data.
type MessageControl = decode.MessageControl

// Message contains raw decoded data and the standards-facing reader
// transmission produced from the same corrected message bits. Data excludes
// symbology identifiers and ECI escape fields and restores literal
// backslashes. Controls preserves the non-data structure.
type Message struct {
	Data               []byte
	ReaderTransmission []byte
	Controls           []MessageControl
}

// DecodeMessage decodes img once and returns raw application data alongside
// the reader transmission. Decode remains the standards-facing shorthand for
// Message.ReaderTransmission.
func DecodeMessage(img image.Image) (Message, error) {
	return guardImage(func() (Message, error) {
		message, err := read.DecodeMessage(img)
		if err != nil {
			return Message{}, err
		}
		return publicMessage(message), nil
	})
}

// publicMessage hands the read's slices over without copying or converting
// them: a message a read returns is already the caller's.
func publicMessage(message *read.Message) Message {
	if message == nil {
		return Message{}
	}
	return Message{
		Data:               message.Data,
		ReaderTransmission: message.ReaderTransmission,
		Controls:           message.Controls,
	}
}
