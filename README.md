# Benchmarking Video Foundation Models for Chicken Behavior Recognition Across Farms

[![GitHub clones since tracking began](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/chickenact-video-benchmark/clones.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/tree/engagement/chickenact-video-benchmark)
[![Unique cloners over 14 days](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/chickenact-video-benchmark/cloners.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/tree/engagement/chickenact-video-benchmark)
[![Repository views since tracking began](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/chickenact-video-benchmark/views.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/tree/engagement/chickenact-video-benchmark)
[![I used this research](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/chickenact-video-benchmark/used.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/issues/1#issuecomment-7968584990 "Add a public thumbs-up reaction to this project's comment")

![Workflow for seven video models. Sample 16 evenly spaced frames per clip, classify the frozen encoder features with a linear classifier, then compare mean macro-F1 across four held-out sites.](figures/figure-1-workflow.svg)

*Figure 1. Experimental workflow for comparing seven video foundation models for cross-farm chicken behavior recognition.*

**How well can video foundation models recognize chicken behavior on farms excluded from classifier training?** The same chicken behavior may appear different across farms due to variations in environmental and recording conditions, making it difficult for models to recognize behaviors in unfamiliar settings. We compared seven pretrained video foundation models across four sites and measured how much their performance changed as we increased the number of labeled training clips.

[Amirivojdan et al.](https://doi.org/10.1016/j.compag.2026.112771) evaluated cross-farm chicken behavior recognition by fine-tuning pretrained video models on ChickenAct. We investigated how well the representations learned during pretraining transfer to chicken behavior recognition without further adaptation of the video encoders, particularly when labeled data are limited.

## Materials and Methods

We used [ChickenAct](https://doi.org/10.5281/zenodo.20672799), the behavior recognition dataset in [ChickenVerse](https://github.com/amirivojdan/ChickenVerse). Each clip shows a focal chicken and has one of 15 behavior labels. After removing redundant copies and excluding identical clips with conflicting labels, we retained **15,235 of 15,250 clips**. The authors identify five farm collections. Two come from the same University of Tennessee research pens (JARTU), so we kept them together and evaluated four site groups.

We held out each site in turn for testing and used **150, 600, 2,400 or all available labeled clips** from the other three sites combined for training. The full training set ranged from 8,849 to 12,387 clips, depending on the held-out site. We used three random seeds to order the training clips. Every model saw the same clips for a given draw, and each larger training subset included the smaller subsets.

We sampled 16 evenly spaced frames per clip and kept the [seven pretrained encoders](reproducibility/README.md#video-encoders) frozen. For each encoder, we averaged its final patch features across space and time to obtain one vector per clip. We fit a separate linear ridge classifier to each set of vectors using the same settings. Only the classifier used the behavior labels.

## Results and Discussion

Our primary metric was **mean macro-F1**. We averaged F1 across the behaviors present at each test site, then averaged the three draws within each site and gave all four sites equal weight. With all training clips included, changing their order left every prediction unchanged.

![Dot plot of mean macro-F1 for seven video foundation models. All seven improved as the number of labeled clips increased from 150 to 600, 2,400 and the full training set.](figures/figure-2-model-comparison.svg)

*Figure 2. Mean macro-F1 (%) across four held-out sites by model and number of labeled training clips. B and L denote Base and Large.*

All seven models improved as the number of labeled training clips increased. V-JEPA 2.1-B led with 150 and 2,400 clips, while V-JEPA-L led with 600. With the full training set, **V-JEPA-L achieved the highest mean macro-F1 (46.51%)**, followed by V-JEPA 2.1-B (45.40%) and VideoMAE V2-B (45.25%).

![Macro-F1 by held-out site using all labeled clips from the other three sites. V-JEPA-L leads at JARTU, F02 and F04. VideoMAE V2-B leads at F03.](figures/figure-3-held-out-sites.svg)

*Figure 3. Wing-flapping examples and macro-F1 scores across all observed behaviors at each held-out site.*

V-JEPA-L led at JARTU, F02 and F04. **F03 was the lowest-scoring site for six of the seven models** and the highest-scoring site for VideoMAE V2-B. On F03, VideoMAE V2-B achieved 47.09% macro-F1 compared with 34.17% for V-JEPA-L.

The [behavior-level results](reproducibility/results/behaviors.csv) show that VideoMAE V2-B outscored V-JEPA-L on 12 of the 15 behaviors at F03. Litter scratching, feeding and head scratching together accounted for 51% of the gap in macro-F1. The largest difference was in litter scratching (388 labeled examples), with F1 scores of 46.78% for VideoMAE V2-B and 8.85% for V-JEPA-L.

Our secondary metric, **worst-site macro-F1**, was each model’s lowest score across the four sites. VideoMAE V2-B ranked third on average but had the highest worst-site score (43.15% at F04). Its best and worst sites differed by 3.94 percentage points, compared with 18.70 points for V-JEPA-L.

### Sensitivity to Temporal and Color Information

We selected the three models with the highest mean macro-F1 using all training labels. We kept each classifier fixed and changed only the held-out clips. In separate tests, we shuffled the 16 frames, repeated the eighth frame 16 times, or converted all frames to grayscale in their original order.

![Macro-F1 for the three leading models on original, shuffled, repeated-frame and grayscale clips. Shuffling lowers every model’s four-site mean and moves V-JEPA 2.1-B ahead of VideoMAE V2-B at F03.](figures/figure-4-temporal-sensitivity.svg)

*Figure 4. Macro-F1 on original and altered videos across four sites and at F03.*

Shuffling reduced mean macro-F1 by 19.36–22.77 percentage points. Repeating one frame brought all three models below 5%. For all three models, walking showed the largest average drop in [behavior F1](reproducibility/results/temporal/behaviors.csv) after shuffling. At F03, VideoMAE V2-B correctly identified 404 of 469 walking clips in their original order. After shuffling, it identified only 15 and classified 348 as running.

**At F03, V-JEPA 2.1-B overtook VideoMAE V2-B after shuffling.** VideoMAE V2-B’s lead over V-JEPA-L narrowed from 12.93 to 3.25 percentage points. Removing color alone left VideoMAE V2-B in first place at 48.76%. These results suggest that frame order contributed to its advantage at F03. Shuffling also creates unnatural transitions, and the [experiment](reproducibility/README.md#5-temporal-sensitivity) cannot isolate the effect of model architecture.

## Conclusion

With all training labels available, V-JEPA-L performed best on average and VideoMAE V2-B performed most consistently across sites. These findings cover four sites and frozen encoders with linear classifiers. Testing on additional farms or fine-tuning the encoders could change the rankings.

## Reproducibility

Run `python reproducibility/check_results.py` to verify the scores in Figures 2–4 from the saved predictions with Python alone. The [reproducibility guide](reproducibility/README.md) includes the exact splits, model checkpoints, evaluation code and instructions for repeating the comparison from the source videos.

*ChickenAct frames and adapted data are credited to Amirivojdan et al. and shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See [data credits and figure sources](reproducibility/README.md#data-credits-and-figure-sources).*
