package evals

import (
	"context"
	"errors"
	"fmt"

	"github.com/trick77/toolkit/llmwire"
)

// errText is a failed call as a run records it: what kind of failure, in
// fixed words, never the error's own text. That text can name the gateway's
// address, and a gateway's error body its key's alias or its team; a run's
// file is made to be committed to a public repository.
func errText(err error) string {
	var api *llmwire.APIError
	if errors.As(err, &api) && api.StatusCode != 0 {
		return fmt.Sprintf("gateway answered %d", api.StatusCode)
	}
	for _, class := range []error{
		llmwire.ErrStreamIdle, llmwire.ErrNoResponseHeaders, llmwire.ErrCallCap, llmwire.ErrRateLimited, llmwire.ErrAuth,
		llmwire.ErrBadRequest, llmwire.ErrMalformedResponse, llmwire.ErrResponseShape, llmwire.ErrSchemaEnforcement,
		llmwire.ErrUpstream, context.DeadlineExceeded, context.Canceled,
	} {
		if errors.Is(err, class) {
			return class.Error()
		}
	}
	return "call failed"
}
