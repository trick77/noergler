package inference

import (
	"github.com/trick77/toolkit/llmwire"
)

// ReviewSchemaName is the strict JSON schema's name on the wire.
const ReviewSchemaName = "review_response"

// ReviewResponseSchema is the strict JSON schema bound to every review call.
//
// It is also token-counted as part of the pre-flight fit check, because the
// gateway bills it as input like everything else. The counted form uses ", "
// and ": " separators, which brings the serialization to 3276 bytes. Go's
// json.Marshal is compact and would count fewer tokens for the same schema,
// moving every pinned total in testdata/assemble_golden.json, so SchemaJSON
// re-inserts the separators rather than marshalling.
func ReviewResponseSchema() map[string]any {
	decisions := enumValues(VerdictDecisions)
	return map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"required": []any{
			"overview", "latest_push", "strengths", "security_performance", "test_coverage",
			"verdict", "review_focus", "findings", "fixed", "pre_existing", "compliance_requirements", "visual_changes",
		},
		"properties": map[string]any{
			"overview":             map[string]any{"type": "string", "minLength": 1},
			"latest_push":          map[string]any{"type": []any{"string", "null"}},
			"strengths":            map[string]any{"type": "array", "maxItems": 4, "items": map[string]any{"type": "string"}},
			"security_performance": map[string]any{"type": "string", "minLength": 1},
			"test_coverage":        map[string]any{"type": "string", "minLength": 1},
			"verdict": map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"required":             []any{"decision", "rationale"},
				"properties": map[string]any{
					"decision":  map[string]any{"type": "string", "enum": decisions},
					"rationale": map[string]any{"type": "string", "minLength": 1},
				},
			},
			"findings": map[string]any{
				"type": "array",
				"items": map[string]any{
					"type":                 "object",
					"additionalProperties": false,
					"required":             []any{"file", "line", "end_line", "evidence", "severity", "category", "confidence", "headline", "comment", "suggestion", "blocking_rule"},
					"properties": map[string]any{
						"file": map[string]any{"type": "string"},
						"line": map[string]any{"type": "integer"},
						// The range's last line, line for one line; code
						// checks it (ValidateFindings).
						"end_line": map[string]any{"type": []any{"integer", "null"}},
						"evidence": map[string]any{
							"type": "array", "minItems": 1, "maxItems": 5,
							"items": map[string]any{"type": "string"},
						},
						"severity":   map[string]any{"type": "string", "enum": []any{"issue", "suggestion"}},
						"category":   map[string]any{"type": "string", "enum": enumValues(Categories)},
						"confidence": map[string]any{"type": "integer", "minimum": 80, "maximum": 100},
						"headline":   map[string]any{"type": "string", "minLength": 1},
						"comment":    map[string]any{"type": "string"},
						"suggestion": map[string]any{"type": []any{"string", "null"}},
						// The id of a blocking rule the finding violates
						// (B<n>), null for none; code checks it (blocking.go).
						"blocking_rule": map[string]any{"type": []any{"string", "null"}},
					},
				},
			},
			"fixed": map[string]any{
				"type": "array",
				"items": map[string]any{
					"type":                 "object",
					"additionalProperties": false,
					"required":             []any{"id", "evidence"},
					"properties": map[string]any{
						"id": map[string]any{"type": "string"},
						"evidence": map[string]any{
							"type": "array", "minItems": 1, "maxItems": 5,
							"items": map[string]any{"type": "string"},
						},
					},
				},
			},
			// Where a person should read first; code checks each place
			// against the diff (ValidateFocus).
			"review_focus": map[string]any{
				"type": "array", "maxItems": MaxFocus,
				"items": map[string]any{
					"type":                 "object",
					"additionalProperties": false,
					"required":             []any{"file", "line", "why"},
					"properties": map[string]any{
						"file": map[string]any{"type": "string"},
						"line": map[string]any{"type": "integer"},
						"why":  map[string]any{"type": "string", "minLength": 1},
					},
				},
			},
			"pre_existing": map[string]any{
				"type": "array", "maxItems": 5,
				"items": map[string]any{
					"type":                 "object",
					"additionalProperties": false,
					"required":             []any{"file", "line", "evidence", "headline", "explanation"},
					"properties": map[string]any{
						"file": map[string]any{"type": "string"},
						"line": map[string]any{"type": "integer"},
						"evidence": map[string]any{
							"type": "array", "minItems": 1, "maxItems": 5,
							"items": map[string]any{"type": "string"},
						},
						"headline":    map[string]any{"type": "string", "minLength": 1},
						"explanation": map[string]any{"type": "string", "minLength": 1},
					},
				},
			},
			"compliance_requirements": map[string]any{
				"type": []any{"array", "null"},
				"items": map[string]any{
					"type":                 "object",
					"additionalProperties": false,
					"required":             []any{"requirement", "met", "file", "quote"},
					"properties": map[string]any{
						"requirement": map[string]any{"type": "string"},
						"met":         map[string]any{"type": "boolean"},
						"file":        map[string]any{"type": []any{"string", "null"}},
						"quote":       map[string]any{"type": []any{"string", "null"}},
					},
				},
			},
			"visual_changes": map[string]any{
				"type": "array", "maxItems": MaxVisualImages,
				"items": map[string]any{
					"type":                 "object",
					"additionalProperties": false,
					"required":             []any{"ids", "change", "visible"},
					"properties": map[string]any{
						"ids": map[string]any{
							"type": "array", "minItems": 1, "maxItems": MaxVisualImages,
							"items": map[string]any{"type": "string"},
						},
						"change":  map[string]any{"type": "string", "minLength": 1},
						"visible": map[string]any{"type": "boolean"},
					},
				},
			},
		},
	}
}

// MaxVisualImages is the most screenshot pairs one review call carries; the
// schema caps visual_changes, and each item's ids, at it. Ten changed pairs take a review's 20
// reads; six left a baseline refresh waiting on a push that may never come.
const MaxVisualImages = 10

// ReviewResponseFormat is the schema as llmwire sends it.
func ReviewResponseFormat() *llmwire.ResponseFormat {
	return &llmwire.ResponseFormat{
		Kind:   llmwire.FormatJSONSchema,
		Name:   ReviewSchemaName,
		Schema: ReviewResponseSchema(),
		Strict: true,
	}
}

// schemaJSON is the exact byte form the schema is counted in: the key order
// written below, with ", " and ": " separators.
//
// It is a literal rather than a marshal of ReviewResponseSchema because Go's
// encoder sorts map keys, and the tokenizer is sensitive to that: when the
// schema was 1492 bytes, it tokenized to 432 in sorted order against 435 in
// this order. The fit check compares against the model's real ceiling, so a
// few-token
// under-count is a (small) permissive drift; pinning the string keeps the
// counted form stable. TestSchemaStringAndMapAgree asserts this stays in
// sync with ReviewResponseSchema.
const schemaJSON = `{"type": "object", "additionalProperties": false, "required": ` +
	`["overview", "latest_push", "strengths", "security_performance", "test_coverage", "verdict", "review_focus", "findings", ` +
	`"fixed", "pre_existing", "compliance_requirements", "visual_changes"], "properties": {"overview": {"type": "string", "minLength": 1}, ` +
	`"latest_push": {"type": ["string", "null"]}, ` +
	`"strengths": {"type": "array", "maxItems": 4, "items": {"type": "string"}}, ` +
	`"security_performance": {"type": "string", "minLength": 1}, ` +
	`"test_coverage": {"type": "string", "minLength": 1}, ` +
	`"verdict": {"type": "object", "additionalProperties": false, "required": ["decision", "rationale"], ` +
	`"properties": {"decision": {"type": "string", "enum": ["approve", "approve_with_followups", ` +
	`"request_changes"]}, "rationale": {"type": "string", "minLength": 1}}}, ` +
	`"review_focus": {"type": "array", "maxItems": 3, "items": {"type": "object", "additionalProperties": false, ` +
	`"required": ["file", "line", "why"], "properties": {"file": {"type": "string"}, "line": {"type": "integer"}, ` +
	`"why": {"type": "string", "minLength": 1}}}}, ` +
	`"findings": {"type": "array", "items": {"type": "object", "additionalProperties": false, ` +
	`"required": ["file", "line", "end_line", "evidence", "severity", "category", "confidence", "headline", "comment", "suggestion", "blocking_rule"], ` +
	`"properties": {"file": {"type": "string"}, "line": {"type": "integer"}, "end_line": {"type": ["integer", "null"]}, ` +
	`"evidence": {"type": "array", "minItems": 1, "maxItems": 5, "items": {"type": "string"}}, ` +
	`"severity": {"type": "string", "enum": ["issue", "suggestion"]}, ` +
	`"category": {"type": "string", "enum": ["bug", "security", "secret", "guideline", "contradiction"]}, ` +
	`"confidence": {"type": "integer", "minimum": 80, "maximum": 100}, ` +
	`"headline": {"type": "string", "minLength": 1}, "comment": {"type": "string"}, ` +
	`"suggestion": {"type": ["string", "null"]}, "blocking_rule": {"type": ["string", "null"]}}}}, ` +
	`"fixed": {"type": "array", "items": {"type": "object", "additionalProperties": false, ` +
	`"required": ["id", "evidence"], "properties": {"id": {"type": "string"}, ` +
	`"evidence": {"type": "array", "minItems": 1, "maxItems": 5, "items": {"type": "string"}}}}}, ` +
	`"pre_existing": {"type": "array", "maxItems": 5, "items": {"type": "object", "additionalProperties": false, ` +
	`"required": ["file", "line", "evidence", "headline", "explanation"], ` +
	`"properties": {"file": {"type": "string"}, "line": {"type": "integer"}, ` +
	`"evidence": {"type": "array", "minItems": 1, "maxItems": 5, "items": {"type": "string"}}, ` +
	`"headline": {"type": "string", "minLength": 1}, "explanation": {"type": "string", "minLength": 1}}}}, ` +
	`"compliance_requirements": {"type": ["array", "null"], "items": {"type": "object", ` +
	`"additionalProperties": false, "required": ["requirement", "met", "file", "quote"], ` +
	`"properties": {"requirement": {"type": "string"}, "met": {"type": "boolean"}, ` +
	`"file": {"type": ["string", "null"]}, "quote": {"type": ["string", "null"]}}}}, ` +
	`"visual_changes": {"type": "array", "maxItems": 10, "items": {"type": "object", "additionalProperties": false, ` +
	`"required": ["ids", "change", "visible"], "properties": {"ids": {"type": "array", "minItems": 1, ` +
	`"maxItems": 10, "items": {"type": "string"}}, ` +
	`"change": {"type": "string", "minLength": 1}, "visible": {"type": "boolean"}}}}}}`

// SchemaJSON is the schema in its pinned byte form, for token counting.
func SchemaJSON() string { return schemaJSON }

// enumValues is a string list as a JSON Schema "enum" wants it.
func enumValues(values []string) []any {
	out := make([]any, len(values))
	for i, v := range values {
		out[i] = v
	}
	return out
}
