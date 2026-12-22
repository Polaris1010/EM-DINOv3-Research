# Unsupervised polarity and scale routing

Head D evaluated on 175 CEM-val images and two internal volumes. FG1 6k uses 3D validation only. Clean-C0 prototype uses the first training view per CEM train collection with positive foreground. One decision per image or volume. Synthetic inversion swaps candidates, ties retain input. Müller is reversed and excluded from normal-polarity rates. No test labels in routing.

|model|source|rule|n|flip %|synthetic recovery %|Dice|PQ|
|---|---|---|---|---|---|---|---|
|FG1-6k|jiang25_vol2|entropy default|1|0.00|NA|0.88152|0.34376|
|FG1-6k|jiang25_vol2|entropy polarity|1|0.00|100|0.88152|0.34376|
|FG1-6k|jiang25_vol2|entropy scale|1|0.00|NA|0.87724|0.32766|
|FG1-6k|jiang25_vol2|cos default|1|0.00|NA|0.88152|0.34376|
|FG1-6k|jiang25_vol2|cos polarity|1|100.00|0|0.79813|0.18546|
|FG1-6k|jiang25_vol2|cos scale|1|0.00|NA|0.87260|0.31471|
|FG1-6k|muller21_high_c1|entropy default|1|0.00|NA|0.93122|0.52874|
|FG1-6k|muller21_high_c1|entropy polarity|1|0.00|NA|0.93122|0.52874|
|FG1-6k|muller21_high_c1|entropy scale|1|0.00|NA|0.92709|0.54317|
|FG1-6k|muller21_high_c1|cos default|1|0.00|NA|0.93122|0.52874|
|FG1-6k|muller21_high_c1|cos polarity|1|100.00|NA|0.86846|0.31379|
|FG1-6k|muller21_high_c1|cos scale|1|0.00|NA|0.92709|0.54317|
|HeadD|cem|entropy default|175|0.00|NA|0.45906|0.52727|
|HeadD|cem|entropy polarity|175|64.57|35.42857142857142|0.27765|0.46768|
|HeadD|cem|entropy scale|175|0.00|NA|0.45587|0.58050|
|HeadD|cem|cos default|175|0.00|NA|0.45906|0.52727|
|HeadD|cem|cos polarity|175|16.00|68.0|0.44683|0.49264|
|HeadD|cem|cos scale|175|0.00|NA|0.46600|0.47699|
|HeadD|jiang25_vol2|entropy default|1|0.00|NA|0.82139|0.51724|
|HeadD|jiang25_vol2|entropy polarity|1|0.00|100|0.82139|0.51724|
|HeadD|jiang25_vol2|entropy scale|1|0.00|NA|0.81937|0.49049|
|HeadD|jiang25_vol2|cos default|1|0.00|NA|0.82139|0.51724|
|HeadD|jiang25_vol2|cos polarity|1|100.00|0|0.69571|0.37605|
|HeadD|jiang25_vol2|cos scale|1|0.00|NA|0.80706|0.52461|
|HeadD|muller21_high_c1|entropy default|1|0.00|NA|0.35478|0.21996|
|HeadD|muller21_high_c1|entropy polarity|1|100.00|NA|0.73656|0.59230|
|HeadD|muller21_high_c1|entropy scale|1|0.00|NA|0.22272|0.15870|
|HeadD|muller21_high_c1|cos default|1|0.00|NA|0.35478|0.21996|
|HeadD|muller21_high_c1|cos polarity|1|100.00|NA|0.73656|0.59230|
|HeadD|muller21_high_c1|cos scale|1|0.00|NA|0.35490|0.21913|
