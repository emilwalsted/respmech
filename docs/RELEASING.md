# Releasing RespMech (maintainer)

One tag cuts everything: pushing `vX.Y.Z` triggers **both** workflows —
[`release.yml`](../.github/workflows/release.yml) builds the signed macOS dmg + Windows MSI
and attaches them to a GitHub release (marked Latest), and
[`publish-pypi.yml`](../.github/workflows/publish-pypi.yml) publishes the `respmech` package
to PyPI via **Trusted Publishing (OIDC)** — no tokens anywhere.

## One-time setup (once per project, no secrets)

On **PyPI** ▸ your account ▸ **Publishing** ▸ *Add a pending publisher*:

| Field | Value |
|---|---|
| PyPI Project Name | `respmech` |
| Owner | `emilwalsted` |
| Repository name | `respmech` |
| Workflow name | `publish-pypi.yml` |
| Environment name | `pypi` |

That is the entire credential setup — PyPI will trust exactly this repo's `publish-pypi.yml`
running in the `pypi` environment, and nothing else. (Optional: repeat on
**test.pypi.org** with environment `testpypi` to enable the dry-run path.)

The `pypi` environment (GitHub ▸ Settings ▸ Environments) accepts only `v*` tags and
`master` (deployment branches and tags, 30-12-2026), so an edited workflow on any other branch
cannot publish. A required reviewer can be added there for a manual gate before publish.

## Per release

1. **Add a [CHANGELOG.md](../CHANGELOG.md) entry** — a new `## vX.Y.Z — YYYY-MM-DD` section
   at the top, above the previous release, with a short lead sentence and bullet points for
   the user-visible changes (`git log <previous-tag>..HEAD --oneline` is the source list; write
   it for a reader, not a commit dump). This is also what respmech.dk's changelog page
   reproduces, so keep it accurate and free of internal-only detail.
   - If an **Unreleased** section already sits above the previous release, it is a
     hand-maintained draft of exactly this list (updated only when explicitly asked, not on
     every commit). Fold its bullets into the new dated entry — double-check nothing landed
     since its last update and nothing in it has gone stale — rather than re-deriving the
     list from scratch. Afterwards, collapse the section back to its empty placeholder and
     wrap it in an HTML comment (see the comment already in CHANGELOG.md) so it stays
     invisible until asked for again.
2. **Bump the version** — `src/respmech/__init__.py`'s `__version__` is the single source
   of truth (the PyPI version derives from it). Keep `[tool.briefcase] version` in
   `pyproject.toml` in sync (briefcase can't read the dynamic version), and bump the
   same file's `__citation_year__` too if the release falls in a new calendar year (it
   feeds the About dialog's citation, which has no other source for the year):

   ```bash
   # e.g. 2.2.0 -> 2.3.0  (edit both, they must match the tag)
   #   src/respmech/__init__.py :  __version__ = "2.3.0"
   #   pyproject.toml           :  [tool.briefcase] version = "2.3.0"
   ```

   Also update the example citation in [`README.md`](../README.md) ("RespMech vX.Y.Z,
   YEAR") to the new version — unlike the About dialog, it is a hand-written string,
   not derived from `__version__`, so it goes stale silently if this step is skipped.
   The same goes for [`CITATION.cff`](../CITATION.cff)'s `version` and `date-released`
   (GitHub's "Cite this repository" box reads them): bump both in the same commit.

3. **Check the entry actually covers the release:**

   ```bash
   python3 tools/check_changelog.py --version vX.Y.Z   # after tagging
   python3 tools/check_changelog.py                    # before, against Unreleased
   ```

   It walks the commits in the range, sets aside the ones that only touch tests, docs,
   CI or tooling, and reports every user-visible change together with the bullet that
   best matches it, weakest match first. It **fails** on the one thing a word
   comparison can be certain of: a change with no trace in the entry at all. Weaker
   matches are a worksheet for you to read, not a verdict — the tool says so itself,
   and the reasoning is in its docstring. A deliberate omission is recorded rather
   than silenced, with `<!-- changelog-skip <sha7> <reason> -->` in CHANGELOG.md.

   `publish-pypi.yml` runs the same check on the tag, so an incomplete entry stops the
   PyPI publish instead of shipping quietly. `ci.yml` prints the worksheet on every
   push, which is the cheap moment to keep the entry honest.

4. **The website's changelog page updates itself.** Nothing to do here, but worth
   knowing why it matters: respmech.dk's changelog page carries a hand-written
   "Coming next" section, and on a release the website's workflow *promotes* that
   section into `vX.Y.Z` (`tools/promote-changelog.py` over there), leaving a fresh
   empty one behind. It promotes rather than generates because that page is the
   reader-facing rewrite of these bullets, in the site's own voice, and no script
   should try to reproduce that from Markdown. It takes only the lead sentence from
   the entry you wrote in step 1.
   The reason it is automated at all: the site's `api/notify.php` builds the
   release-notification e-mail from that section, matched by `id="vX-Y-Z"`, and
   answers 404 without it. So a missing section used to mean the mailing list
   silently got nothing. Keep "Coming next" on respmech.dk up to date as you merge;
   the promotion is automatic, the announcement is not: only **Actions ▸ Announce a
   release** in the website repo mails the list, and you run it by hand (see step 5).

5. **Check the page says all of it** — from the website clone, beside this one:

   ```bash
   cd ../respmech-website
   python3 tools/check-coverage.py --version vX.Y.Z --changelog ../respmech/CHANGELOG.md
   ```

   Step 3 asks whether the entry covers the commits. This asks whether the *page*
   covers the entry, which is a different question with the same failure mode: v2.3.3
   went out with nine entries in CHANGELOG.md and six bullets on the page, because two
   fixes were written here while the release was being cut and never over there. The
   e-mail is built from the page, so those two were never announced.

   Before the tag it reads "Coming next", which is the moment when fixing it costs
   nothing. The verdict is a count, not a text comparison: matching the two by wording
   was measured and does not work, because the page deliberately says the same thing
   in different words. An entry that does not belong on the public page says so next
   to itself, and the reason becomes part of the record:

   ```markdown
   - Removed an unnecessary import of the compute core just to open a window
     <!-- site: 0 internal "Removed an unnecessary import" no visible difference -->
   ```

   The website's deploy workflow runs the same check after promoting. It cannot fail
   the deploy, and it sends nothing: since 03-08-2026 the deploy does not call
   `notify.php` at all, and the only thing that mails the subscribers is
   **Actions ▸ Announce a release** in the website repo, run by hand after ticking
   its confirmation box (that you have previewed the mail). On a shortfall the deploy
   writes a **Not ready to announce** verdict into its run summary with the recipe,
   and the Announce workflow runs the same check as a hard gate and refuses to send
   while it finds one (an inconclusive check — API down, no `CHANGELOG.md` — does not
   block), because `notify.php` sends once per version and a thin mail cannot be
   taken back.

   To read the announcement itself before it goes out, `php tools/preview-mail.php`
   in the website repo renders it to a file, and **Actions ▸ Send a test release
   e-mail** sends the real thing to one allowlisted address without touching the
   subscriber list or spending the release's one announcement.

6. **Verify locally** (optional but recommended):

   ```bash
   python -m pytest tests/unit tests/golden/test_golden.py -q
   python -m build && python -m twine check dist/*
   ```

7. **Commit and land on `master`** — the workflows must exist at the tagged commit, so the
   tag has to point at `master` (as the signing pipeline already requires).

8. **Tag and push:**

   ```bash
   git tag v2.3.0            # must equal __version__
   git push origin v2.3.0
   ```

That is it. CI then: runs the test gate → builds sdist+wheel → checks the built version
equals the tag → publishes to PyPI; and separately builds and attaches the installers to a
GitHub release. (The Windows MSI is Authenticode-signed locally afterwards — see
[SIGNING.md](SIGNING.md).)

## Requesting a release without pushing a tag

Some maintainer environments can push branches but are not allowed to push tags. For those
there is a second way to perform step 8, and only step 8 (everything before it is unchanged):
[`release-request.yml`](../.github/workflows/release-request.yml) creates the tag server-side
when it sees an **empty** commit whose first line is exactly `Release vX.Y.Z`, directly on top
of `master`'s current tip, on the branch `release-request`:

```bash
git fetch origin
git checkout -B release-request origin/master
git commit --allow-empty -m "Release v2.3.0"   # must equal __version__
git push --force origin release-request
```

The run then **waits for the maintainer's approval** (the `release-tag` environment, below).
Once approved, [`.github/scripts/release_tag.sh`](../.github/scripts/release_tag.sh) checks the
request and creates an annotated tag **on `master`'s tip**, not on the request commit, so the
tag points at `master` exactly as a hand-pushed one does. It refuses, without creating
anything, when the first line is not the exact form (plain semver only), when the request is
not one plain empty commit (the tag lands on its parent, so a change carried by the request
would silently miss the release), when `master` has moved since the request, when the version
differs from `__version__` on `master`, or when the tag already exists on another commit (a
tag is never moved). The reason is in the run's summary. Re-running a request that already
succeeded is harmless. `ci.yml` deliberately does not run for this branch.

**One-time setup, and the one thing that is easy to get wrong:** a tag pushed with the
workflow's own `GITHUB_TOKEN` does **not** start other workflows, so `release.yml` and
`publish-pypi.yml` would never run, nothing would say why, and a repeated request could not
repair it (it would find the tag already present and push nothing). The tag is therefore
pushed with `RELEASE_TAG_TOKEN`: a fine-grained personal access token limited to this
repository, with *Contents: Read and write* and nothing else (in particular not *Workflows*,
which would let the token rewrite the release workflows). Without the secret the workflow
refuses before it creates anything; there is no fallback. When the token expires the checkout
step fails visibly: create a new token and replace the secret. Should the very first real
request be rejected at `git push` with a message about creating or updating a workflow
without the `workflows` permission, no tag was created: push the tag by hand as in step 8 and
revisit the token.

**What actually guards it:** for a push, GitHub takes the workflow file *and* the script from
the pushed commit, so the script's checks protect against mistakes, not against anyone with
write access to the repository (who could equally push the tag itself). The enforced gate is
the `release-tag` environment (GitHub ▸ Settings ▸ Environments): `RELEASE_TAG_TOKEN` is
stored as a secret **of that environment**, not of the repository, and the environment has
the maintainer as required reviewer. GitHub hands an environment secret to a job only after
the review is given, so nothing is tagged, built or published without that one approval,
whoever pushed the request. Keep it that way: never add `RELEASE_TAG_TOKEN` as a plain
repository secret, and revoke the token if it may have leaked.

## Dry-run to TestPyPI

Before a real release, GitHub ▸ Actions ▸ **Publish to PyPI** ▸ *Run workflow*, with the
**tag** field left empty, publishes the current build to **TestPyPI** (environment
`testpypi`), never to real PyPI. It needs the optional publisher on test.pypi.org (above); without
it the last step stops with `invalid-publisher`, after everything else has run. Verify with:

```bash
pip install -i https://test.pypi.org/simple/ respmech
```

## When the tag's PyPI publish did not finish

If the tag-triggered *Publish to PyPI* run failed or timed out before uploading (the GitHub
release and the installers are a separate workflow and are unaffected), publish **that same
tag** instead of cutting a new version: GitHub ▸ Actions ▸ **Publish to PyPI** ▸ *Run
workflow*, branch **master**, **tag** `vX.Y.Z`. The run refuses unless it runs from master
and the tag is plain semver, exists and lies on master's history. It then checks the tag
out and runs the same test gate, numerical golden, changelog check, build and
version-equals-tag check as the tag push, and publishes to PyPI in the `pypi` environment. It shares the tag push's
concurrency group, so the two can never upload side by side. One thing is left out on
purpose: no PEP 740 attestation is uploaded, because a run on master would attest master's
tip as the source commit, not the tag's. A tag push still uploads one.

This is not a re-upload: a version PyPI already has is refused by PyPI, and the rule below
stands. The `pypi` environment accepts `master` next to the `v*` tags for exactly this route:
keep it when the rule is edited, or the publish job stops there.

First used for 2.5.0 (16-10-2026), whose tag-triggered gate ran out of time; see
`docs/beslutninger.md`.

## Notes

- **A PyPI version is immutable** — you cannot re-upload `X.Y.Z`. If a release is broken,
  bump the patch (e.g. `2.3.1`) and tag again; never try to overwrite. (A version that never
  reached PyPI is not broken, only unpublished: see the section above.)
- **No tokens.** Trusted Publishing means there is nothing to rotate or leak. Do not add a
  `PYPI_API_TOKEN` secret or a `twine upload` step.
- **Actions are pinned to commits,** with the version as a comment
  (`actions/checkout@3d3c42e5… # v7.0.1`): a tag can be moved to other code, a commit cannot.
  GitHub refuses anything else in this repository (Settings ▸ Actions ▸ General ▸ *Require
  actions to be pinned to a full-length commit SHA*), and
  `tests/unit/test_workflow_actions_pinned.py` says so before a push. To bump one:
  `gh api repos/<owner>/<repo>/commits/<tag> --jq .sha` gives the commit (not the annotated
  tag object, whose own SHA is a different one); change the SHA and the comment on every line
  that uses the action, and make a dry-run before a release when it is one the release uses.
- **Zenodo DOI** — with the GitHub↔Zenodo integration enabled (Zenodo ▸ Account ▸
  GitHub), each new tagged release is archived automatically as a new version of the
  same record, and the concept DOI `10.5281/zenodo.3270825` keeps resolving to the
  newest one; that concept DOI, not a version-specific one, is what the README and the
  site's citation reference. The integration has silently stopped archiving before: it
  went dark after v1.0.1 in 2023 because Zenodo's stored GitHub authorisation had
  expired. Every release event it received after that failed (visible only as "Failed"
  rows on Zenodo's GitHub settings page, while the webhook on GitHub kept answering
  202), and no v2.x release was archived until `tools/zenodo_backfill.py` added them
  through Zenodo's REST API in October 2026, with their original release dates. So,
  after tagging, check the project's Zenodo page to confirm the new version actually
  landed, rather than assuming the automation is still working. If it did not land:
  on zenodo.org ▸ Account ▸ Linked accounts disconnect and reconnect GitHub, then
  Account ▸ GitHub ▸ **Sync now** (a "request failed (400)" there is the
  expired-authorisation symptom), toggle the repository off and on, and run
  `python3 tools/zenodo_backfill.py plan` followed by `backfill` (sandbox first; the
  tool's docstring has the whole procedure) to add the missed release. The tool needs a
  personal access token with the scopes `deposit:write` and `deposit:actions` in
  `~/.config/zenodo.env` (`ZENODO_TOKEN=…`, mode 600; `ZENODO_SANDBOX_TOKEN` for the
  sandbox); nothing in the repository or in CI holds it.
- **`.zenodo.json`** sets the licence, creator, keywords and description of every
  archived version, and deliberately sets NO `title` and NO `related_identifiers`: a
  key in that file replaces the integration's default outright, and the defaults
  (title `emilwalsted/respmech: RespMech vX.Y.Z`, a related identifier pointing at the
  tag's tree) are what every existing record uses. `CITATION.cff` is read by GitHub's
  "Cite this repository" box, not by Zenodo while `.zenodo.json` exists.
