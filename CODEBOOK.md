# Annotation Codebook: PVPS and Regret in r/Vasectomy and r/postvasectomypain

Version 1.0, frozen before labeling begins. Changes after that point get a new
version number and are reported in the paper.

## Unit of analysis

One Reddit post (title + body). Comments are not labeled. Read the whole post
before labeling. Label what the author **reports**, not what you infer.

## Labels

Every post gets all five fields. Use `9` for "cannot tell" only where allowed.

| field | values | meaning |
|---|---|---|
| `stage` | `pre`, `early`, `late`, `reversal`, `other` | where the author is relative to their vasectomy |
| `pvps` | `0`, `1` | author reports own (or partner's) pain persisting 3+ months after vasectomy |
| `regret` | `0`, `1` | author states regret about having had the vasectomy |
| `secondhand` | `0`, `1` | post is about someone else (partner, friend), not the author |
| `notes` | free text | anything a second reader would need to agree with you |

### `stage`

- `pre`: has not had the procedure yet (considering, scheduled, asking questions)
- `early`: had it, less than 3 months ago, or recovery-phase language with no duration given ("day 4", "last week", "just got snipped")
- `late`: had it 3 or more months ago, or clearly long-term ("two years out", "had mine in 2019")
- `reversal`: post is primarily about reversal surgery or fertility restoration
- `other`: general discussion, news, humor, polls, surveys, no personal procedure status

If a post could be `early` or `late` and the duration is not stated, choose `early`.

### `pvps` (primary target)

Code `1` when **all** of these hold:

1. The author (or the person they are posting for) has had a vasectomy.
2. They report pain, aching, discomfort, or soreness in the scrotum, testicles, groin, epididymis, or with ejaculation/erection.
3. That pain was present **at or beyond 3 months** after the procedure, whether or not it later resolved.

Code `0` otherwise, including:

- pain under 3 months, or duration not stated
- asking whether PVPS is common, without reporting their own
- fear of PVPS before the procedure
- pain resolved before 3 months
- numbness, swelling, lumps, or granuloma **without** pain
- pain clearly attributed to something else (hernia, infection diagnosed and treated, kidney stone)

Edge rules:

- "3 months" exactly counts as `1`.
- "Still hurts" with `stage = late` and no other duration cue: `1`. With `stage = early` or unknown: `0`.
- Intermittent pain counts if it spans the 3-month mark ("flares up every few weeks, 8 months out").
- Pain that started late (e.g., at 6 months, pain-free before) counts as `1`.
- A follow-up post ("update: 1 year, still in pain") is labeled on its own content; do not look up the author's history.
- If the post names a diagnosis of PVPS, post-vasectomy pain syndrome, or chronic orchialgia by a clinician, code `1` regardless of stated duration.

### `regret`

Code `1` when the author explicitly states they regret the procedure, wish they had not done it, or would not do it again. Do not infer regret from pain alone. "Mixed feelings" or "not sure it was worth it" is `0`; "worth it despite the pain" is `0`.

### `secondhand`

Code `1` when the author is a partner, parent, or friend describing someone else's experience. Label `stage`, `pvps`, and `regret` for the person described. These posts are kept but can be excluded in sensitivity analyses.

## What not to do

- Do not label on the title alone.
- Do not search the user's other posts.
- Do not use upvotes, comments, or subreddit as evidence; the subreddit is a sampling stratum, not a label cue.
- Do not skip hard cases; label them and explain in `notes`.

## Calibration round

Before labeling the full set, both annotators label the same 50 posts independently, compare, and resolve differences by amending this codebook (version bump). Then label the rest. For the agreement subset, each annotator labels blind to the other's labels.

## Examples

| post excerpt | stage | pvps | regret | why |
|---|---|---|---|---|
| "Scheduled for Friday, how bad is the pain really?" | pre | 0 | 0 | has not had it |
| "Day 5, left side aches when I sit, normal?" | early | 0 | 0 | under 3 months |
| "4 months post-op and still a dull ache on the left. Uro says give it time." | late | 1 | 0 | pain at 3+ months |
| "Two years out, zero issues, best decision ever." | late | 0 | 0 | no pain |
| "Had it in 2021. Pain started around month 6 and never left. Wish I'd never done it." | late | 1 | 1 | late-onset pain, explicit regret |
| "Husband is 7 months out and still can't sit through a movie without pain" | late | 1 | 0 | secondhand = 1 |
| "Diagnosed with PVPS last week, 10 weeks post op" | early | 1 | 0 | clinician diagnosis overrides duration |
| "Reversal consult next week, we want another kid" | reversal | 0 | 0 | reversal post, no pain |
