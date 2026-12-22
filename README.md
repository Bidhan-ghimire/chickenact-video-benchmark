# Benchmarking Video Foundation Models for Chicken Behavior Recognition Across Farms

![Three frames of a chicken flapping its wings, the frozen encoder and linear classifier, and two predictions for the same clip. V-JEPA-L predicts wing flapping and V-JEPA 2.1-B predicts stretching.](figures/figure-1-workflow.png)

*Figure 1. Three sampled frames show a chicken flapping its wings at JARTU, the held-out site. We trained a separate linear classifier for each frozen encoder using the same 600 labeled clips from the other three sites. Both predictions come from the first training draw.*

**How well can a video model recognize chicken behavior on a farm it has never seen during classifier training?** A camera mounted above a research pen and one placed near floor level in a poultry house can capture very different views of the same behavior. We compared seven pretrained video foundation models across four sites and measured how much their performance changed as we increased the number of labeled training clips.

## Materials and Methods

We used [ChickenAct](https://doi.org/10.5281/zenodo.20672799), the behavior recognition dataset in [ChickenVerse](https://github.com/amirivojdan/ChickenVerse). Each clip shows a focal chicken and has one of 15 behavior labels. After removing redundant copies and excluding identical clips with conflicting labels, we retained **15,235 of 15,250 clips**. The authors identify five farm collections. Two come from the same University of Tennessee research pens (JARTU), so we kept them together and evaluated four site groups.

We held out each site in turn and sampled **150, 600, 2,400 or all available labeled clips** from the other three sites combined. For example, when testing on F02, we selected 600 clips from a pool of 12,387 and evaluated on all 2,848 F02 clips. We repeated the sampling with three seeds. Every model saw the same clips for a given draw, and each larger training subset included the smaller subsets.

We sampled 16 evenly spaced frames per clip and kept the [seven pretrained encoders](reproducibility/README.md#video-encoders) frozen. For each encoder, we averaged its final patch features across space and time to obtain one vector per clip. We fit a separate linear ridge classifier to each set of vectors using the same settings. Only the classifier used the behavior labels.

## Results and Discussion

**Table 1. Chicken behavior recognition on held-out sites.** We calculated macro-F1 over the behaviors present at each test site, averaged the three draws within each site, then gave each site equal weight. Bold values mark the highest score in each column. B and L denote Base and Large.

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

The model choice changed when we considered performance at the weakest site. With 600 labels, **VideoMAE V2-B** ranked third on average but achieved the highest minimum score across sites (28.08%). V-JEPA-L fell to 25.01% on F03. VideoMAE V2-B led on F03 at every label count.

The [behavior-level results](reproducibility/results/behaviors.csv) help explain the F03 difference. With all available training labels, VideoMAE V2-B scored 47.09% on F03 and V-JEPA-L scored 34.17%. On the 388 litter-scratching clips, their class F1 scores were 46.78% and 8.85%, respectively. That single behavior accounted for 2.53 percentage points of the overall gap.

## Conclusion

For a new farm, the choice depends on how much weight we give to performance at the weakest site. V-JEPA-L and V-JEPA 2.1-B led on average across the four label counts. VideoMAE V2-B had the highest minimum site score with 600, 2,400 and all available labels. Four sites provide limited evidence about new farms. Fine-tuning or a classifier that learns to weight frames could also change these rankings.

## Reproducibility

Run `python reproducibility/check_results.py` to verify Table 1 from the saved predictions with Python alone. The [reproducibility guide](reproducibility/README.md) includes the exact splits, model checkpoints, evaluation code and instructions for repeating the comparison from the source videos.

*ChickenAct frames and adapted data are credited to Amirivojdan et al. and shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See [data credits and figure sources](reproducibility/README.md#data-credits-and-figure-sources).*
