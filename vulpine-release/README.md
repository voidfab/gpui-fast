# vulpine-release

The ten gpui-fast crates in their published form (package names `gpui-fast`, `gpui-fast-macos`, `gpui-fast-apple`,
...), generated from this branch's `crates/` by the release script, unchanged:

```
bun script/prepare-release.ts --tag v<version>
rm -rf vulpine-release && cp -R target/release-workspace vulpine-release
```

then this README restored. It exists so a Cargo `[patch.crates-io]` entry can take the crates from git by rev
(`gpui-fast = { git = "https://github.com/voidfab/gpui-fast", rev = "..." }`): the source workspace's packages are
named `gpui`, `gpui_macos`, ... at versions that do not match the published ones, so Cargo would not find them.
Regenerate it in the branch's last commit whenever a commit below it changes `crates/` (`--tag v0.1.17` on branch
`vulpine-2026-11-22`, the stack rebased onto longbridge/gpui-fast main 7a4beb1, 22 commits past v0.1.17, with #158
reverted for the 0.3.12 snapshot crates; branch `vulpine-2026-11-22-2` adds the shader-effect blit order fix; branch `vulpine-0.1.17-2-backdrop` adds the backdrop blur, FOX9-a010dd; branch `vulpine-0.1.17-3-halffloat` adds the half-float surface path, FOX9-a443f2; branch `vulpine-0.1.17-4-squircle` adds continuous corners, FOX9-cb9e18; branch `vulpine-0.1.17-5-hiddenwake` holds a hidden window's Metal link until it shows, FOX9-53a849; branch `vulpine-picks-1` adds ten upstream fixes as cherry-picks: press and release without redrawing every view, image size limits, the accessibility and IME fixes, FOX9-fdce11, then the in-frame painter's replay test fixed, FOX9-43b370); vulpine's
`tools/apps/upstream_patches.py verify` checks that it matches a fresh `prepare-release` of the tagged commit.

Not part of longbridge/gpui-fast. The vulpine patches are the commits on this branch above the upstream tag; each
names its vulpine item and the patch file it was ported from.