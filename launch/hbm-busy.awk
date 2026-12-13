# Read only the independent 32 GiB HBM field; PCI/bus/AICPU fields are ignored.
{ for (j=2; j<NF; j++) {
  field=$j; gsub(/^[ \t]+|[ \t]+$/, "", field)
  if (field ~ /^[0-9]+[ \t]*\/[ \t]*32768$/) {
    split(field,memory,"/"); seen++; if (memory[1]+0>512) busy++
  }
}}
END {if (!seen) exit 2; print busy+0}