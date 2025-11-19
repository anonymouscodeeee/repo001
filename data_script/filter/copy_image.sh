#!/bin/bash
# Copy the discarded negative example images to output/blacklist and rename them

# Define the destination directory
dst="output/blacklist"
mkdir -p "$dst"

# Define (FileKey, NodeID) pairs
files=(
  "0bHGqq6Kn158aKuGl4SWUO 2:106"
  "0QClReXckIWLJS4rWDGIiM 1:13"
  "0fbbGmNE7s0TTipbyNrjZ9 10:12613"
  "0JkHqXTk7OiUPvJG1iU80Z 52:1882"
  "0kA838KLD081Dmo95Z80IA 1:2"
  "0lMI1F8Kf63CcGL7YDEBY3 1:2"
  "0nw4rYhmtpfeJZwLdLMXi3 1:2"
  "0QClReXckIWLJS4rWDGIiM 6:1099"
  "0W5bUFSCVPljsPGXjRwCg4 11:2024"
  "6QcOKSCPDBPIjM31il9vNz 536:6628"
)

# Iterate and copy
for entry in "${files[@]}"; do
    filekey=$(echo $entry | cut -d' ' -f1)
    nodeid=$(echo $entry | cut -d' ' -f2)
    nodeid_clean=$(echo "$nodeid" | tr ':' '_')
    src="output/page_filter/clipsim_filtered/inter_filekey/$filekey/$nodeid.png"
    dstfile="$dst/${filekey}_${nodeid_clean}.png"

    if [[ -f "$src" ]]; then
        cp "$src" "$dstfile"
        echo "✅ Copied: $src → $dstfile"
    else
        echo "⚠️ File not found: $src"
    fi
done
