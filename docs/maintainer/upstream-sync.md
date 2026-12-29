# Upstream sync (selective adoption)

ninfer-v100xN is an independent fork of [tuxKOH/firefly](https://github.com/tuxKOH/firefly),
licensed Apache-2.0. We do **not** track upstream blindly: every upstream change is
reviewed and adopted only if it fits this project's target — 2x V100 (sm_70), TP2, the
1208 MTP artifact, and the standby orchestration. Some upstream updates are deliberately
skipped. Publishing our own Releases / ghcr Packages does **not** require upstream
consent under Apache-2.0; we only must keep the LICENSE, the NOTICE attribution, and
mark our modifications (see `NOTICE`).

## Remotes

- `origin`   = `mizuno1982/ninfer-v100xN` (this repo; SSH deploy key, writable)
- `upstream` = `tuxKOH/firefly` (read-only reference)

## Process

1. Fetch and list what is new upstream:

   ```sh
   git fetch upstream
   git log origin/master..upstream/master --oneline
   ```

2. For each candidate commit decide **adopt** or **skip**. Review the diff, not just the
   subject. Prefer `git cherry-pick <sha>` for isolated fixes; use a merge only for a
   coherent batch that belongs together.
3. Keep the minimal-change principle: fix only what must be fixed to integrate; do not
   opportunistically clean up unrelated code.
4. Record every decision in the ledger below (adopted / skipped + one-line reason).
5. After adopting changes, bump the version record: `scripts/bump-version.sh`.

## Exclusion list (skip by default)

Do **not** adopt upstream changes that:

- target hardware other than sm_70 / V100 (RTX 4090/5090, Blackwell, other arches);
- require CPU features the host lacks (no AVX512/VNNI on the Xeon E5-2650L v3 Haswell);
- replace or conflict with this fork's standby orchestration / deploy layout;
- introduce CI/workflow systems this fork does not run;
- change the model artifact format or the 1208 MTP head without a qualified reason.

Add new exclusions here as they arise, each with a one-line reason.

## Publishing

```sh
scripts/release.sh        # tag the current HEAD with the VERSION version, push master + tag
scripts/publish-image.sh  # build the runtime image and push it to ghcr
```

The ghcr repository is `ghcr.io/mizuno1982/ninfer-v100xn` — **all lowercase**. Docker
rejects a repository name with an uppercase character before any upload happens.

Two tags are published from one image: the version tag (`v0.4.2`) and the floating
`sm70` tag.

`docker push` of this image fails on large blobs with `timeout awaiting response
headers`: the two engine binaries are ~530 MB each, and ghcr refuses a blob upload
larger than 4 MiB, so the client has to split the blob and re-issue a commit request
that outlives the default HTTP timeout. Re-running `docker push` restarts the same
upload and fails the same way. `scripts/push-ghcr-blobs.sh` uploads the missing blobs
through the registry API in 4 MiB chunks; after that `docker push` only has to publish
the manifest. `scripts/publish-image.sh` calls it automatically when the first push
fails.

## Decision ledger

| Upstream commit | Date | Decision | Reason |
|---|---|---|---|
| _(none yet)_ | | | |