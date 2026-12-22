# Benchmarking Video Foundation Models for Chicken Behavior Recognition Across Farms

[![GitHub clones since tracking began](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/chickenact-video-benchmark/clones.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/tree/engagement/chickenact-video-benchmark)
[![Unique cloners over 14 days](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/chickenact-video-benchmark/cloners.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/tree/engagement/chickenact-video-benchmark)
[![Repository views since tracking began](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/chickenact-video-benchmark/views.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/tree/engagement/chickenact-video-benchmark)

![Workflow for seven video models. Sample 16 evenly spaced frames per clip, classify the frozen encoder features with a linear classifier, then compare mean macro-F1 across four held-out sites.](figures/figure-1-workflow.png)

*Figure 1. Experimental workflow for comparing seven video foundation models for cross-farm chicken behavior recognition.*

**How well can video foundation models recognize chicken behavior on farms excluded from classifier training?** The same chicken behavior may appear different across farms due to variations in environmental and recording conditions, making it difficult for models to recognize behaviors in unfamiliar settings. We compared seven pretrained video foundation models across four sites and measured how much their performance changed as we increased the number of labeled training clips.

## Materials and Methods

We used [ChickenAct](https://doi.org/10.5281/zenodo.20672799), the behavior recognition dataset in [ChickenVerse](https://github.com/amirivojdan/ChickenVerse). Each clip shows a focal chicken and has one of 15 behavior labels. After removing redundant copies and excluding identical clips with conflicting labels, we retained **15,235 of 15,250 clips**. The authors identify five farm collections. Two come from the same University of Tennessee research pens (JARTU), so we kept them together and evaluated four site groups.

We held out each site in turn and sampled **150, 600, 2,400 or all available labeled clips** from the other three sites combined. For example, when testing on F02, we selected 600 clips from a pool of 12,387 and evaluated on all 2,848 F02 clips. We repeated the sampling with three seeds. Every model saw the same clips for a given draw, and each larger training subset included the smaller subsets.

We sampled 16 evenly spaced frames per clip and kept the [seven pretrained encoders](reproducibility/README.md#video-encoders) frozen. For each encoder, we averaged its final patch features across space and time to obtain one vector per clip. We fit a separate linear ridge classifier to each set of vectors using the same settings. Only the classifier used the behavior labels.

## Results and Discussion

**Table 1. Chicken behavior recognition on held-out sites.** Our primary metric was **mean macro-F1**. We calculated macro-F1 over the behaviors present at each test site, averaged the three draws within each site, then gave each site equal weight. Bold values mark the highest score in each column. B and L denote Base and Large.

| Video foundation model | 150 clips | 600 clips | 2,400 clips | All training clips |
| --- | ---: | ---: | ---: | ---: |
| V-JEPA-L | 21.20% | **32.38%** | 39.18% | **46.51%** |
| V-JEPA 2.1-B | **22.83%** | 32.02% | **39.51%** | 45.40% |
| VideoMAE V2-B | 20.16% | 30.53% | 38.42% | 45.25% |
| V-JEPA 2-L | 19.18% | 28.06% | 35.53% | 42.31% |
| VideoMAE-B | 17.95% | 26.31% | 32.02% | 37.61% |
| InternVideo2-B | 17.47% | 24.71% | 29.60% | 33.87% |
| VideoPrism-B | 16.91% | 24.37% | 29.48% | 32.88% |

V-JEPA-L had the highest mean macro-F1 with 600 labels and with all available labels. V-JEPA 2.1-B led with 150 and 2,400 labels. At 600 labels the two models were separated by just **0.36 percentage points**. The difference changed direction in one of the three paired draws, so the results give little reason to favor one of these two models consistently.

![Macro-F1 by held-out site for seven encoders trained with 600 clips. V-JEPA 2.1-B leads at JARTU, V-JEPA-L at F02 and F04, and VideoMAE V2-B at F03.](figures/figure-2-held-out-sites.png)

*Figure 2. Examples of wing flapping from the four sites and macro-F1 across all supported behaviors at each site. Dark green marks the highest score in each column. The images illustrate differences in the footage. All test clips contributed to the scores.*

We used **worst-site macro-F1** as a secondary metric to check whether a high average concealed poor performance at one site. For each model and label budget, we took the lowest of the four site scores after averaging the three draws within each site. With 600 labels, VideoMAE V2-B ranked third on average but had the highest worst-site score. Both VideoMAE V2-B and V-JEPA-L scored lowest on F03, where VideoMAE V2-B reached 28.08% and V-JEPA-L reached 25.01%.

VideoMAE V2-B also had the highest worst-site score with 2,400 labels (37.03%) and all available labels (43.15%). It led on F03 at every label count.

The [behavior-level results](reproducibility/results/behaviors.csv) help explain the F03 difference. With all available training labels, VideoMAE V2-B scored 47.09% on F03 and V-JEPA-L scored 34.17%. On the 388 litter-scratching clips, their class F1 scores were 46.78% and 8.85%, respectively. That single behavior accounted for 2.53 percentage points of the overall gap.

## Conclusion

V-JEPA-L and V-JEPA 2.1-B each achieved the highest mean macro-F1 at two of the four label budgets. Their rankings varied with the number of labeled clips and the site held out for testing. Four sites provide limited evidence about new farms. Fine-tuning or a classifier that learns to weight frames could also change these rankings.

## Reproducibility

Run `python reproducibility/check_results.py` to verify Table 1 from the saved predictions with Python alone. The [reproducibility guide](reproducibility/README.md) includes the exact splits, model checkpoints, evaluation code and instructions for repeating the comparison from the source videos.

*ChickenAct frames and adapted data are credited to Amirivojdan et al. and shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See [data credits and figure sources](reproducibility/README.md#data-credits-and-figure-sources).*
