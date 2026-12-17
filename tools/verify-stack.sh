#!/usr/bin/env bash
# Metadata includes locked packages that cargo tree can omit when optional
# dependencies are inactive. Only the application must include the full inventory.
set -euo pipefail
cd -P -- "$(dirname -- "$0")/.."
inventory=doc/stack-crates.tsv
if (( $# > 1 )) || [[ ${1:-} != "" && $1 != --workspaces ]]; then
    echo "Usage: $0 [--workspaces]" >&2
    exit 2
fi

verify() {
    local dir=$1
    shift
    local options=(--manifest-path "$dir/Cargo.toml" "$@")
    local lock=(--locked)
    # These three standalone workspaces do not ship lockfiles.
    case "$dir" in
        stack/ash|stack/tracel-ash|stack/burn/examples/dqn-agent)
            if [[ ! -f $dir/Cargo.lock ]]; then lock=(); fi ;;
    esac

    cargo metadata --format-version 1 "${lock[@]}" "${options[@]}" |
        jq -r '.packages[] | [.name, .version, (.source // "local"), .manifest_path, .repository] | @tsv' |
        awk -F '\t' -v root="$PWD" -v dir="$dir" '
            NR == FNR {
                if (FNR == 1) next
                if ($1 in version) {
                    print "Duplicate inventory entry:", $1
                    failed = 1
                }
                version[$1] = $2
                manifest[$1] = root "/" $3 "/Cargo.toml"
                next
            }
            $1 in version {
                seen[$1]++
                if ($2 != version[$1] || $3 != "local" || $4 != manifest[$1]) {
                    print "Unexpected package:", $0
                    failed = 1
                }
                next
            }
            $1 ~ /^(burn|cubek|cubecl|wgpu|naga|ash|tracel-ash)(-|$)/ ||
            $5 ~ /github\.com\/(tracel-ai\/(burn|cubek|cubecl|cubecl-hip|tracel-ash)|gfx-rs\/wgpu|ash-rs\/ash)(\.git|\/|$)/ {
                if (dir != "." && $3 == "local" && index($4, root "/stack/") == 1) next
                print "Unexpected stack crate:", $0
                failed = 1
            }
            END {
                for (name in version) {
                    if (dir != "." && !seen[name]) continue
                    if (seen[name] != 1) {
                        print "Expected exactly one package:", name
                        failed = 1
                    }
                    count++
                }
                if (failed || !count) exit 1
                print "metadata:", count, "local packages from the inventory"
            }
        ' "$inventory" -

    cargo tree --locked --workspace --target all --prefix none --format '{p}' "${options[@]}" |
        awk -v root="$PWD" '
            NR == FNR {
                if (FNR > 1) expected[$1] = $1 " v" $2 " (" root "/" $3 ")"
                next
            }
            $1 in expected {
                sub(/ \(proc-macro\)/, "")
                sub(/ \(\*\)$/, "")
                if ($0 != expected[$1]) {
                    print "Unexpected tree entry:", $0
                    failed = 1
                }
                if (!seen[$1]++) count++
            }
            END {
                if (failed || !count) exit 1
                print "tree:", count, "active local packages from the inventory across all targets"
            }
        ' "$inventory" -
}

echo "Default features"
verify .
echo "All application features"
verify . --all-features

if [[ ${1:-} == --workspaces ]]; then
    for dir in stack/{burn,burn/examples/dqn-agent,cubek,cubecl,cubecl-hip,wgpu,ash,tracel-ash}; do
        echo "$dir"
        verify "$dir" --all-features
    done
fi
