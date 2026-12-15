#!/usr/bin/env bash
# Dựng bản gọn của nhánh dang-ky-vat rồi đẩy lên GitHub (nhánh main), không đụng nhánh làm việc.
#   bash scripts/dang_github.sh            # dựng + push
#   bash scripts/dang_github.sh --dry-run  # chỉ dựng, in danh sách, không push
# Bỏ: .claude/, .vscode/, mọi *.md trừ README.md, file báo cáo (docs/baocao_cuoiki, docs/hinh_ve_lai, docs/poster).
# Thêm: dataset nhẹ training/objects/dataset/yolo_B và yolo_S05 (bỏ dòng `path:` tuyệt đối trong data.yaml).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
SRC=${SRC:-dang-ky-vat}
DS=training/objects/dataset
export GIT_INDEX_FILE="$(git rev-parse --git-dir)/publish_index"
rm -f "$GIT_INDEX_FILE"
git fetch -q origin main
git read-tree "$SRC"
git ls-files | grep -E '^(\.claude/|\.vscode/|docs/baocao_cuoiki/|docs/hinh_ve_lai/|docs/poster/)|\.md$' \
  | grep -vx 'README.md' | tr '\n' '\0' | xargs -0 -r git rm -q --cached --
for d in yolo_B yolo_S05; do
  git add -f "$DS/$d/images" "$DS/$d/labels"
  for y in "$DS/$d"/*.yaml; do
    blob=$(grep -v '^path:' "$y" | git hash-object -w --stdin)
    git update-index --add --cacheinfo 100644 "$blob" "$y"
  done
  [ -f "$DS/$d/split_summary.json" ] && git add -f "$DS/$d/split_summary.json"
done
tree=$(git write-tree)
echo "Số file: $(git ls-files | wc -l)"
git ls-files | awk -F/ '{print $1}' | sort | uniq -c
if [ "${1:-}" = "--dry-run" ]; then echo "tree $tree (chưa push)"; rm -f "$GIT_INDEX_FILE"; exit 0; fi
if [ "$(git rev-parse origin/main^{tree})" = "$tree" ]; then echo "GitHub đã giống bản này."; rm -f "$GIT_INDEX_FILE"; exit 0; fi
commit=$(git commit-tree "$tree" -p origin/main -m "Cập nhật mã nguồn từ $SRC ($(git rev-parse --short "$SRC"))")
rm -f "$GIT_INDEX_FILE"
git push origin "$commit:refs/heads/main"
