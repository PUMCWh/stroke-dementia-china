# Dementia among stroke survivors in China

Analysis code for *Dementia among stroke survivors in China: Estimates for 2025 and projections to 2050*. Citation details will be added following publication.

## Data access and layout

Obtain the CHARLS survey and 2018 HCAP modules from [China Health and Retirement Longitudinal Study](https://charls.pku.edu.cn/en/). Obtain the specified harmonized CHARLS and LASI releases from the [Gateway to Global Aging Data](https://g2aging.org/harmonized-data/overview) and the LASI-DAD files from the [HCAP data access portal](https://hcap.g2aging.org/harmonized-hcap-data/get-data). LASI-DAD can also be requested through the [AD Workbench](https://www.alzheimersdata.org/lasi-dad). The analysis requires the release versions named below. Survey data are distributed by their providers under their respective access terms and are absent from this repository.

For the independent survey analysis, request access to the Chinese Longitudinal Healthy Longevity Survey (CLHLS) from the [Peking University Open Research Data Platform](https://doi.org/10.18170/DVN/WBO7LK). Download `CLHLS_2018_cross_sectional_dataset_15874.rar` from the 1998–2018 release and extract the SAV member named below.

The four data directory settings in `config.toml` point to directories with this layout. Retain the filename capitalization, especially on case-sensitive systems.

```text
charls/
  2011charls/health_status_and_functioning.dta
  2013charls/Health_Status_and_Functioning.dta
  2015charls/Health_Status_and_Functioning.dta
  2018charls/
    Demographic_Background.dta
    Cognition.dta
    Insider.dta
    Health_Status_and_Functioning.dta
    Weights.dta
    Sample_Infor.dta
  2020charls/
    Demographic_Background.dta
    Health_Status_and_Functioning.dta
    Sample_Infor.dta
    Exit_Module.dta
  Harmonized_CHARLS_D/H_CHARLS_D_Data.dta
charls_wave6/
  CHARLS-W6-2021.zip
  CHARLS-W6-2022.zip
  CHARLS-W6-2023.zip
lasi/
  Harmonized LASI-DAD/h_dad_w1a3.dta
  Raw LASI-DAD/dad_cog_w1a.dta
  Raw LASI-DAD/dad_inf_w1a.dta
  Harmonized LASI (A.3)/H_LASI_a3.dta
clhls/
  clhls_2018_cross_sectional_dataset_15874.sav
```

CHARLS counties, the first-stage sampling units, are identified by the first six digits of communityID, as described in the CHARLS 2011 baseline user guide.

`inputs/` contains aggregate dementia, stroke and calibration inputs from Jia et al. (2020), Tu et al. (2023), CHARLS and the stroke classification sensitivity assumptions. The lower self-report sensitivity scenario uses age-specific validation estimates from Yamagishi et al. (2009). `external_benchmarks.csv` gives the published estimates from Kuźma et al. (2018) and Craig et al. (2022). The national forecast inputs include both-sex population counts from [China Population Census Yearbook 2020, Table 3-1](https://www.stats.gov.cn/sj/pcsj/rkpc/7rp/zk/html/A0301.xls) and both-sex five-year age counts from [World Population Prospects 2024](https://population.un.org/wpp/), China, location 156, estimates and medium variant. The projection population series uses the 2020 census as the base. The Global Burden of Disease sensitivity analysis uses the China aggregate inputs for 2018 and 2023 from the [GBD Results tool](https://vizhub.healthdata.org/gbd-results/). The IQCODE crosswalk, education crosswalk and score ranges describe the harmonized measurements.

## Run the analysis

1. Create and activate a Python 3.12 virtual environment.
2. Run `python -m pip install -r requirements.txt`.
3. Copy `config.example.toml` to `config.toml` and set the four data directories. Relative paths resolve from the repository directory. Set `workers` to the number of concurrent workers the computer can support.
4. Run `python run_all.py`.

The pipeline reads the designated survey data in place and writes full-precision CSV results to `outputs/tables/`. Intermediates under `outputs/cache/` can contain participant-derived values and must be kept under the survey providers' data access terms. The pipeline records module runtimes in `outputs/module_timings.csv`. The full run includes 500 joint resamples, separate household and county resampling for the secondary analyses, and 5,000 simulations per national scenario. Allow about one hour on a recent computer with six to eight available workers. Available memory and processor speed affect runtime.

## Dementia classification definitions

| Definition | Inputs and use |
|---|---|
| V0 | Cognitive tests and informant report. The primary definition uses IQCODE and Blessed functional items. |
| V1 | Cognitive tests and IQCODE, excluding Blessed functional items. |
| V2 | Cognitive tests only. |
| V3 | Cognitive tests without figure copying or the three-step command. Used to establish the common analysis sample. |

## Analysis labels in result files

| Label | Meaning |
|---|---|
| `V0_main` | Primary definition with the primary calibration to the national dementia survey. |
| `V0_age_only`, `V0_crude_education`, `V0_uncal` | Calibration to age only, calibration to age and crude education ratios, and no calibration. |
| `V0_weighted`, `V0_trim`, `V0_ridge` | Classifier trained with survey weights, with weights trimmed at the 95th percentile, and with ridge penalisation. |
| `V0_notassessed_missing` | Items recorded as not assessed treated as missing. |
| `V0_exclude_denial`, `V0_exclude_ge6`, `V0_IPW` | Excluding participants who later denied stroke, excluding participants with six or more years of education, and weighting for the probability of being classifiable. These use the `V0_main` calibration parameters. |
| `common_sample_V0`, `common_sample_V1`, `common_sample_V2` | Primary, no-functional-items and test-only definitions in the sample classifiable with all definitions. |
| `V0_iq14` | Primary definition using the 14-item IQCODE that excludes two items potentially affected by motor function. |
| `V1_iq14` | Definition without Blessed functional items, using the same 14-item IQCODE. |
| `main_prior`, `wide_prior` | Primary and wider prior distributions for the positive predictive value of self-reported stroke. |
| `Tu_PPV` | Positive predictive value anchored to the national stroke survey (Tu et al., 2023). |
| `k1_5` | Dementia risk 1.5 times higher among people who misreported stroke. |
| `Se_JPHC` | Lower sensitivity of self-report, from the Japan Public Health Center-based study (Yamagishi et al., 2009). |
| `T_` prefix | National estimates corrected for misclassification of self-reported stroke, under the setting that follows the prefix. |
| `R_self_report` | National estimates using self-reported stroke without correction. |

## From modules to reported results

| Modules | Principal result files in `outputs/tables/` | Use in the paper (Table S and Figure S refer to the supporting information) |
|---|---|---|
| `01_data.py`–`05_point_estimates.py` | `calibration_targets_achieved.csv`, `calibration_age_education_probabilities.csv` | Participant flow, harmonized measurement and calibration. Figure S1 and Tables S1 and S4. |
| `06_joint_bootstrap.py`–`08_model_sensitivity.py` | `bootstrap_PR_PD.csv`, `bias_analysis_summary.csv`, `vascular_pr_2018.csv`, `age_spline_pr_2018.csv`, `crude_pr_2018.csv` | Standardized prevalence ratios and differences. Figure 2 and Tables S9 and S11. |
| `09_national.py` | `national_estimates_all.csv`, `national_inputs.csv`, `gbd_scenario_2018.csv`, `gbd_scenario_2023.csv`, `lower_sensitivity_bias.csv` | Table 2, Figures 1 and 3, Figures S3 and S6, and Tables S5, S7, S8, S11, and S20. |
| `10_performance.py` | `classifier_coefficients_all_submodels.csv`, `classifier_coefficients_full_models.csv`, `LASI_vs_CHARLS_characteristics.csv`, `model_performance_LASI.csv`, `model_performance_own_pattern_LASI.csv`, `calibration_curves.csv` | Classification model coefficients (data file), Tables S2, S3, and S6, and Figure S2. |
| `11_subgroups.py` | `subgroup_PR_PD.csv`, `subgroup_contrasts.csv` | Figure 3 and Table S12. |
| `12_prepare_longitudinal.py`–`16_incident_vascular.py` | `incident_stroke_prevalence.csv`, `lasi_calibration_by_stroke.csv`, `iqcode_age_benchmark.csv`, `informant_report_analyses.csv`, `classifier_prediction_decomposition.csv`, `long_group_time_event_estimates.csv`, `long_mixed_model_estimates.csv`, `long_imputed_cognition_pooled_estimates.csv`, `vascular_adjusted_incident.csv` | Figures S5 and S6, and Tables S13, S18, S19, and S22. |
| `17_predictive_validity.py` | `predictive_validity_wave6_regression.csv`, `predictive_validity_wave6_auc.csv`, `predictive_validity_wave6_counts.csv`, `predictive_validity_segmented_and_firth_regression.csv`, `predictive_validity_segmented_auc.csv`, `predictive_validity_segmented_and_firth_counts.csv` | Predictive validity and follow-up outcomes in Table S16. |
| `18_reported_summaries.py` | `participant_characteristics.csv`, `participant_flow.csv`, `benchmark_external_prevalence.csv`, `benchmark_relative_comparison.csv` | Table 1, Figures S1 and S6, and Tables S21 and S23. |
| `19_classification_bias.py` | `classification_bias_grid.csv`, `classification_bias_thresholds.csv`, `lasi_relative_calibration.csv` | Differential misclassification of dementia by stroke status. Table S15 and Figure S4. |
| `20_independent_survey.py` | `independent_survey_prevalence.csv`, `independent_survey_sample.csv` | Cognitive impairment by stroke status in an independent national survey. Table S17. |
| `21_motor_items.py` | `motor_items_sensitivity.csv` | Informant definitions without IQCODE items potentially affected by motor function. Table S11 and Figure S3. |
| `22_lasi_cross_validation.py` | `lasi_cross_validation.csv`, `lasi_cross_validation_coverage.csv` | Household-grouped cross-validation of the classification in LASI-DAD. Tables S13 and S15. |
| `23_paired_definitions.py` | `paired_definition_comparison.csv` | Dementia definitions compared in the same draws. Table S11. |
| `24_event_time_support.py` | `event_time_support.csv` | Stroke participants contributing to each event time. Table S19. |
| `25_test_completion.py` | `test_completion.csv` | Completed cognitive tests and expected dementia cases by stroke status and age. Table S10. |
| `26_informant_only_validation.py` | `informant_only_validation.csv` | Household-grouped cross-validation in LASI-DAD using informant measures only. Table S14. |

## License

The code is available under the MIT License. See [LICENSE](LICENSE).
Files in the input directory are subject to the terms of their original sources.

- Global Burden of Disease Study 2023 estimates are subject to IHME's data-use terms. See the [IHME non-commercial data user agreement](https://www.healthdata.org/sites/default/files/files/free-of-charge_non-commercial_user_agreement.pdf).
- World Population Prospects 2024 is licensed under [CC BY 3.0 IGO](https://creativecommons.org/licenses/by/3.0/igo/). Cite United Nations, Department of Economic and Social Affairs, Population Division (2024), [World Population Prospects 2024, Online Edition](https://population.un.org/wpp/).
- Cite the National Bureau of Statistics of China for population counts from [China Population Census Yearbook 2020, Table 3-1](https://www.stats.gov.cn/sj/pcsj/rkpc/7rp/zk/html/A0301.xls).
- Cite the publications identified in the source column of the external input and benchmark CSVs. Each aggregate estimate retains its original attribution.
