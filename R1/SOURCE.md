# Source cohort and field definitions

The study used an ordered extract of the adult emergency department cohort described by [Hong et al.](https://doi.org/10.1371/journal.pone.0201016). The analysis data match rows 1 through 204,247 (excluding the header) of the 560,486-row dataset2.csv. This is a file-order subset. The label Kaggle in the results refers to this subset.

The [related Kaggle distribution](https://www.kaggle.com/datasets/maalona/hospital-triage-and-patient-history-data) lists an R data file. Its row order and representation have not been verified against the CSV. A different distribution may produce different results. The reconstruction below starts with the matching CSV or an archive containing that file at its root. Do not sort or deduplicate it.

## Rebuild the working file

In the repository root, with the R1 environment active, run

```sh
python R1/Code/prepare_source.py /path/to/dataset2.csv basic_slice_prem/Data/Raw/triage_cleaned_working.csv
```

Use an empty output path. This step replaces notebook 01 when starting from the CSV. The script reads only the 40 selected fields. It checks the cohort size, disposition, several event and missingness counts, and the category labels. These are consistency checks, not proof that two distributions have identical ordering. The reconstructed file matched the saved analysis table across 204,247 rows and 60 columns after CSV parsing. There are 63,660 admissions and 140,587 discharges.

[The field map](Code/prepare_source.py) lists the 40 working names with their source columns. The other columns encode the outcome, original hour category, arrival and vital missingness, heart-rate substitution, disagreement and six predictor flags. Three hour categories carry date-like spreadsheet labels for compatibility with the fitted categorical models. They are four-hour bins. The precision conversion for five triage vitals matches the saved spreadsheet values. Missing arrival mode is flagged before filling with Unknown.

## Reading the registry

- The abdominal pain, chest pain and headache variables are history indicators (abdomnlpain, chestpain, headachemig). Back pain uses cc_backpain. An abdominal pain rule does not establish the reason for this visit.
- The chd alias uses hrtvalvedx, a heart valve disorder indicator. Cardiovascular history combines this with hypertension. The diabetes variable uses diabmelnoc. Unclassified is a history field.
- hr is triage_vital_hr. When missing, the numeric predictor uses pulse_last. The raw missingness indicator stays set. Oxygen saturation uses spo2_last. Both last values represent historical measurements. External fields are proxies and differ in timing and coding.
- The frozen registry uses the original variable names. Interpret them with the field map. The initial temperature predicate is excluded from the revised fixed-rule analyses. See Appendix A3 for the diagnostic tree audit.

Copy Registry/approved_slice_registry_FINAL.csv into basic_slice_prem/Data/Raw before the registry-dependent steps. For the initial notebooks see the [run guide](../Documentation/RUN_GUIDE.md). The primary split has 142,972 development, 30,637 validation and 30,638 test encounters. Preserve encounter order when joining the generated files. Work with private copies of all records and intermediate predictions.
