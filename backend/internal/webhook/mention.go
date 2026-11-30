package webhook

import (
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/trick77/noergler/internal/lang"
)

// userMention is a Bitbucket mention as a comment's raw text holds it: a
// username bare (`@sjh`) or quoted when it holds anything else
// (`@"jan.saner@example.com"`), the inverse of render.Mention. The character
// before the @ is no letter, digit or address part, so "foo@bar.ch" is no
// mention. Unicode-aware on purpose: RE2's classes are ASCII.
var userMention = regexp.MustCompile(`(?:^|[^\pL\pN_.@"/])@(?:"([^"\n]+)"|([\pL\pN_][\pL\pN._-]*))`)

// MentionsOther reports whether text mentions a user other than bot. A
// reply that does is addressed to that user, not to the bot (user,
// 2026-11-16), unless it mentions the bot too; the caller checks that.
//
// Code does not count: "`@Transactional` fehlt" mentions nobody. A bare
// annotation in prose ("@Override fehlt") does, accepted: whoever means the
// bot writes its name.
func MentionsOther(text, bot string) bool {
	for _, m := range userMention.FindAllStringSubmatch(lang.WithoutCode(text), -1) {
		name := m[1]
		if name == "" {
			// A sentence may end right after the name: "frag @sjh."
			name = strings.TrimRight(m[2], ".-")
		}
		if name != "" && !strings.EqualFold(name, bot) {
			return true
		}
	}
	return false
}

// MentionsBot reports whether text tags bot, by BotMentions' rule. Code
// counts here, unlike MentionsOther: whoever writes the bot's name means it.
func MentionsBot(text, bot string) bool {
	return len(BotMentions(text, bot)) > 0
}

// BotMentions is where text tags bot: the byte range of each `@bot` or
// `@"bot"`, any case. Looser before the @ than userMention, so markdown and
// quotes around it still count ("_@noergler_", "(@noergler)", `"@noergler`,
// "ok.@noergler"): only a letter or digit there makes it an address part
// ("foo@noergler.ch"). The bare name ends at a boundary: no letter, digit,
// "_" or "-" after it, and no "." followed by one, so "@noergler." ends a
// sentence while "@noergler-teamb", "@noergler2" and "@noergler.lead" are
// someone else. The routing gate and the question's stripping both read
// this, so they never drift apart.
func BotMentions(text, bot string) [][2]int {
	if bot == "" {
		return nil
	}
	q := regexp.QuoteMeta(bot)
	re := regexp.MustCompile(`(?i)@(?:"` + q + `"|` + q + `)`)
	var out [][2]int
	for _, m := range re.FindAllStringIndex(text, -1) {
		start, end := m[0], m[1]
		if before, _ := utf8.DecodeLastRuneInString(text[:start]); start > 0 && isAlnum(before) {
			continue
		}
		if quoted := text[start+1] == '"'; !quoted && !nameEnds(text[end:]) {
			continue
		}
		out = append(out, [2]int{start, end})
	}
	return out
}

// nameEnds reports whether a bare name followed by rest ends there. A run
// of "." and "_" continues the name only when a letter, digit or "-"
// follows it ("@noergler.lead", "@noergler_x"); otherwise it is a sentence
// end or markdown ("@noergler.", "_@noergler_").
func nameEnds(rest string) bool {
	run := strings.TrimLeft(rest, "._")
	r, _ := utf8.DecodeRuneInString(run)
	return run == "" || !isAlnum(r) && r != '-'
}

func isAlnum(r rune) bool { return unicode.IsLetter(r) || unicode.IsNumber(r) }
