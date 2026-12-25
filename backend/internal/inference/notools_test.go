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

// Tools reach a model only where the caller put them on the request: a review
// request without Tools offers none on a tool-capable model, and a finding
// reply has no way to.
func TestToolsOnlyWhereTheRequestHasThem(t *testing.T) {
	review := &fakeGateway{chatBody: chatBody(`{"findings": []}`)}
	toolClient(t, review).Review(context.Background(), ReviewRequest{Prompt: "p"})
	if review.gotChat != 1 {
		t.Fatalf("review calls = %d, want 1", review.gotChat)
	}
	if toolsSent(t, review.lastChatBody) {
		t.Error("a review request without Tools offers some")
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

// systemSent is the system message of a gateway request body.
func systemSent(t *testing.T, body []byte) string {
	t.Helper()
	var req wireBody
	if err := json.Unmarshal(body, &req); err != nil {
		t.Fatal(err)
	}
	if len(req.Messages) == 0 || req.Messages[0].Role != "system" {
		t.Fatalf("no system message first in %s", body)
	}
	s, _ := req.Messages[0].Content.(string)
	return s
}

// The widened scope is the mention Q&A's, with and without tools; a
// finding reply keeps the PR-only message.
func TestSystemMessagePerCall(t *testing.T) {
	plain := &fakeGateway{chatBody: chatBody(`{"answer": "a"}`)}
	reviewClient(t, plain).Mention(context.Background(), MentionRequest{Prompt: "p"})
	if plain.gotChat != 1 {
		t.Fatalf("plain mention calls = %d, want 1", plain.gotChat)
	}
	if toolsSent(t, plain.lastChatBody) {
		t.Fatal("the plain mention offers tools")
	}
	if got := systemSent(t, plain.lastChatBody); got != MentionQASystemMessage {
		t.Errorf("plain mention system message = %q, want MentionQASystemMessage", got)
	}

	looped := &fakeGateway{chatBody: chatBody(`{"answer": "a"}`)}
	runs := 0
	toolClient(t, looped).Mention(context.Background(), MentionRequest{Prompt: "p",
		Tools: []MentionTool{countingTool("noergler_help", &runs)}})
	if looped.gotChat != 1 {
		t.Fatalf("tool mention calls = %d, want 1", looped.gotChat)
	}
	if !toolsSent(t, looped.lastChatBody) {
		t.Fatal("the tool mention offers no tools")
	}
	if got := systemSent(t, looped.lastChatBody); got != MentionQASystemMessage {
		t.Errorf("tool mention system message = %q, want MentionQASystemMessage", got)
	}

	reply := &fakeGateway{chatBody: chatBody(`{"intent": "question", "answer": "a"}`)}
	toolClient(t, reply).FindingReply(context.Background(), FindingReplyRequest{Prompt: "p"})
	if reply.gotChat != 1 {
		t.Fatalf("finding reply calls = %d, want 1", reply.gotChat)
	}
	if got := systemSent(t, reply.lastChatBody); got != MentionSystemMessage {
		t.Errorf("finding reply system message = %q, want MentionSystemMessage", got)
	}
}
