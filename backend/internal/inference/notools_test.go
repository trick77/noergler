package inference

import (
	"context"
	"encoding/json"
	"testing"
)

// toolsSent reports whether the gateway request body offers tools.
func toolsSent(t *testing.T, body []byte) bool {
	t.Helper()
	var req struct {
		Tools []json.RawMessage `json:"tools"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		t.Fatal(err)
	}
	return len(req.Tools) > 0
}

// The tools, and with them the handbook, the API reference and the team's
// cost, reach a model through the mention Q&A only: a review and a
// finding reply on a tool-capable model send none.
func TestOnlyTheMentionOffersTools(t *testing.T) {
	review := &fakeGateway{chatBody: chatBody(`{"findings": []}`)}
	toolClient(t, review).Review(context.Background(), ReviewRequest{Prompt: "p"})
	if review.gotChat != 1 {
		t.Fatalf("review calls = %d, want 1", review.gotChat)
	}
	if toolsSent(t, review.lastChatBody) {
		t.Error("a review request offers tools")
	}

	reply := &fakeGateway{chatBody: chatBody(`{"intent": "question", "answer": "a"}`)}
	toolClient(t, reply).FindingReply(context.Background(), FindingReplyRequest{Prompt: "p"})
	if reply.gotChat != 1 {
		t.Fatalf("finding reply calls = %d, want 1", reply.gotChat)
	}
	if toolsSent(t, reply.lastChatBody) {
		t.Error("a finding-reply request offers tools")
	}

	mention := &fakeGateway{chatBody: chatBody(`{"answer": "a"}`)}
	runs := 0
	toolClient(t, mention).Mention(context.Background(), MentionRequest{Prompt: "p",
		Tools: []MentionTool{countingTool("noergler_help", &runs)}})
	if mention.gotChat != 1 {
		t.Fatalf("mention calls = %d, want 1", mention.gotChat)
	}
	if !toolsSent(t, mention.lastChatBody) {
		t.Error("a mention with tools offers none: the check above proves nothing")
	}
}
