#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Download the USC Hand MRI dataset (CC BY 4.0): 4 subjects x 12 poses, files 1-48.
#   NAME="..." ORG="..." ./download.sh <folder>
# The site asks who is downloading; NAME and ORG are sent to its form. Its session returns the same file again
# when reused, so every file gets a fresh session. Each zip's inner folder is printed as a check.
set -eu
: "${NAME:?set NAME (sent to the dataset's download form)}" "${ORG:?set ORG (sent to the dataset's download form)}"
cd "$1"; B=https://viterbi-web.usc.edu/~jbarbic/hand-mri-dataset
for i in $(seq 1 48); do s=$(( (i-1)/12 + 1 )); p=$(( (i-1)%12 + 1 )); n=$(printf "s%02dp%02d.zip" $s $p)
  [ "$(stat -c %s "$n" 2>/dev/null || echo 0)" -gt 1000000 ] && unzip -tq "$n" >/dev/null 2>&1 && continue
  rm -f jar.txt
  curl -s -c jar.txt -b jar.txt --max-time 30 -o /dev/null "$B/download-file.php?file_id=$i"
  curl -s -c jar.txt -b jar.txt --max-time 30 -o /dev/null -G --data-urlencode "personalName=$NAME" --data-urlencode "organization=$ORG" "$B/form.php"
  curl -s -c jar.txt -b jar.txt --max-time 900 -L -o "$n" "$B/download-file.php"
  echo "$n $(stat -c %s "$n") $(unzip -l "$n" 2>/dev/null | sed -n 5p | awk '{print $4}')"
done; rm -f jar.txt
