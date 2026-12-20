set -eu
for m in smoke formal lock eval;do
 bash rescue_start.sh "$1" rescue_joint.py "$2"_30000 "$m"
done
