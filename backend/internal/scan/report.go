package scan

import "context"

// reportPending posts what is reportable for the team (critical findings
// not yet in a scan PR) and returns a day outcome override ("" = none,
// store.ScanDayReportNoPermission when the bot may not write). Runs on the
// worker; ctx carries team= and no stage deadline, so it bounds its own
// Bitbucket calls. Filled in by the report unit.
func (r *Runner) reportPending(ctx context.Context, team string) string { return "" }
