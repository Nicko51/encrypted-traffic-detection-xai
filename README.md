# Privacy-Preserving Framework for Malicious Encrypted Traffic Detection Using Flow-Based Behavior Analysis and Explainable AI (XAI)

A research prototype that detects potentially malicious encrypted
network traffic using flow-level behavioural metadata without inspecting
or decrypting packet payloads. It combines machine-learning
classification, SHAP-based explainability, robustness experiments, and a
Flask dashboard.

> **Data note:** Raw datasets and large generated data files are not
> included in this repository. Download the public datasets from their
> original sources and generate the processed files locally.

## Project objectives

1.  Identify flow-level behavioural features that help distinguish
    benign and malicious traffic.
2.  Train and compare XGBoost, LightGBM, and MLP classifiers.
3.  Explain global model behaviour and individual predictions using
    SHAP.
4.  Evaluate sensitivity to simulated packet-padding and timing-jitter
    changes.
5.  Demonstrate the framework through a dashboard with simulation and
    experimental Wi-Fi monitoring modes.

## Research questions

-   Which flow-level behavioural features are useful for distinguishing
    malicious from benign encrypted traffic?
-   Which evaluated model provides the most suitable detection
    performance?
-   How can SHAP make model decisions easier to understand?
-   How robust is the framework when traffic behaviour is modified?

## Architecture

### Dataset-based pipeline

``` mermaid
flowchart TD
 A["CSE-CIC-IDS2018 and HIKARI-2021"] --> B["Cleaning and flow-feature preparation"]
 B --> C["70 / 15 / 15 stratified split"]
 C --> D["Scaling and model preparation"]
 D --> E["XGBoost / LightGBM / MLP"]
 E --> F["Benign or malicious prediction"]
 F --> G["SHAP explanations"]
 G --> H["Flask dashboard and alerts"]
 E --> I["Robustness experiments"]
```

### Experimental Real Wi-Fi pipeline

``` mermaid
flowchart TD
 A["Laptop Wi-Fi interface"] --> B["Npcap and Scapy"]
 B --> C["Temporary PCAP"]
 C --> D["CICFlowMeter"]
 D --> E["Map extracted fields to 76 CIC features"]
 E --> F["Saved scaler and XGBoost"]
 F --> G["SHAP"]
 G --> H["Dashboard"]
```

The Real Wi-Fi mode is an experimental extension. It processes traffic
visible to the laptop's selected Wi-Fi interface; it does not
automatically capture every device's traffic on the network.

## Datasets

  Dataset                 Flows      Benign   Malicious   Model features
  ----------------- ----------- ----------- ----------- ----------------
  CSE-CIC-IDS2018     6,659,532   5,329,008   1,330,524               76
  HIKARI-2021           555,278     517,582      37,696               79

### Download sources

-   **CSE-CIC-IDS2018 official page:**
    https://www.unb.ca/cic/datasets/ids-2018.html
-   **CSE-CIC-IDS2018 on AWS Open Data:**
    https://registry.opendata.aws/cse-cic-ids2018/
-   **HIKARI-2021 on Zenodo:** https://zenodo.org/records/6463389

### Prepare the data locally

1.  Create/use the project's `data/` directory.
2.  Download CSE-CIC-IDS2018 from the official source.
3.  Download HIKARI-2021 from Zenodo and extract the CSV if it is
    compressed.
4.  Put the files in the paths expected by the preprocessing
    notebooks/scripts. Update local paths if your folder layout differs.
5.  Run the preprocessing workflow to generate the files needed by the
    dashboard.

The current dashboard expects:

``` text
data/processed_splits.pkl
data/hikari_splits.pkl
```

These generated files are intentionally excluded from Git. Check the
paths in `app.py` and run the relevant preprocessing code before
starting the dashboard.

## Methodology

The research follows a Design Science Research approach because it
develops and evaluates a working detection artifact.

-   Binary labels: `Benign = 0`, `Malicious = 1`.
-   Stratified data split: 70% training, 15% validation, 15% testing.
-   Identifier and non-behavioural fields are removed to reduce
    dataset-specific memorisation.
-   `StandardScaler` is fitted on the training data only and then
    applied to validation and test data to reduce data leakage.
-   Evaluation metrics: accuracy, precision, recall, F1-score, ROC-AUC,
    and confusion matrix.

### Models

  -----------------------------------------------------------------------
  Model                               Purpose
  ----------------------------------- -----------------------------------
  XGBoost                             Primary gradient-boosted tree
                                      classifier

  LightGBM                            Secondary gradient-boosted tree
                                      classifier

  MLP                                 Neural-network baseline with hidden
                                      layers of 128, 64, and 32 neurons
  -----------------------------------------------------------------------

The current classifier performs binary benign/malicious classification.
It is not a validated multi-class attack-family classifier.

## SHAP explainability

SHAP (SHapley Additive exPlanations) estimates how input features
contribute to a model prediction.

-   **Global feature importance:** shows features with the largest
    average influence.
-   **Beeswarm plot:** shows the direction and distribution of feature
    contributions.
-   **Local waterfall plot:** explains the contributions for one
    selected flow.

In the project's explanation view, positive SHAP contributions push the
output towards the malicious class and negative contributions push it
towards the benign class. SHAP values are feature contributions, not
probabilities.

## Recorded benchmark results

Values are percentages.

  Dataset           Model        Accuracy   Precision   Recall   F1-score   ROC-AUC
  ----------------- ---------- ---------- ----------- -------- ---------- ---------
  CSE-CIC-IDS2018   XGBoost         97.94       97.36    92.21      94.71     99.01
  HIKARI-2021       XGBoost         91.37       42.00    69.00      52.00     94.65
  HIKARI-2021       LightGBM        92.00       43.00    68.00      52.00     94.75
  HIKARI-2021       MLP             93.00       51.00    21.00      29.00     94.59

On HIKARI-2021, the MLP has higher accuracy but much lower
malicious-class recall and F1-score. This illustrates why accuracy alone
can be misleading on imbalanced data. These are benchmark results, not a
guarantee of real-world enterprise performance.

## Robustness experiments

The project simulates changes to selected flow features:

-   **Packet padding:** modifies packet-size, byte, payload, and related
    features.
-   **Timing jitter:** modifies timing and inter-arrival-time features.

Recorded CSE-CIC-IDS2018 XGBoost F1-scores:

  Condition                  F1-score
  ------------------------ ----------
  Baseline                     0.9471
  Packet padding +0.5 SD       0.6281
  Packet padding +1.0 SD       0.5617
  Timing jitter +0.5 SD        0.9219
  Timing jitter +1.0 SD        0.9228

The model is more sensitive to the tested packet-padding changes than to
the tested timing-jitter changes.

**Limitation:** These tests modify standardized feature values. They are
sensitivity experiments, not full packet-level transformations followed
by flow re-extraction. The HIKARI robustness export used a fixed 0.5
threshold, while the main HIKARI evaluation used a validation-tuned
threshold. Those results therefore do not use an identical threshold.

## Dashboard

The Flask dashboard contains four main areas:

1.  **Overview:** model metrics and comparison charts.
2.  **SHAP Explorer:** global feature importance and explanations for
    individual flows.
3.  **Live Monitor:** held-out CIC test-flow simulation and experimental
    Real Wi-Fi Scan mode.
4.  **Robustness:** comparison of baseline, packet-padding, and
    timing-jitter tests.

The simulation mode uses held-out CIC test flows. The Real Wi-Fi mode
captures laptop-visible traffic, extracts flow features with
CICFlowMeter, and sends them to the trained XGBoost model. SHAP explains
the resulting prediction.

Real Wi-Fi traffic has no ground-truth labels in this prototype.
Therefore, the live Wi-Fi mode can display predictions and a
malicious-flow rate, but it cannot calculate real-world detection
accuracy without independently labelled traffic.

## Technology stack

  Area               Tools
  ------------------ ------------------------------------------------
  Programming        Python
  Data processing    pandas, NumPy
  Machine learning   scikit-learn, XGBoost, LightGBM
  Explainability     SHAP
  Dashboard          Flask, Flask-SocketIO
  Visualisation      Matplotlib, Chart.js
  Packet capture     Npcap, Scapy
  Flow extraction    CICFlowMeter
  Notifications      plyer
  Development        Anaconda, Jupyter Notebook, Visual Studio Code

## Installation and execution

### 1. Clone the repository

``` bash
git clone https://github.com/YOUR-GITHUB-USERNAME/encrypted-traffic-detection-xai.git
cd encrypted-traffic-detection-xai
```

Replace `YOUR-GITHUB-USERNAME` with your GitHub username.

### 2. Create and activate a virtual environment

``` bash
python -m venv .venv
```

Windows PowerShell:

``` powershell
.venv\Scripts\activate
```

### 3. Install dependencies

If the repository includes `requirements.txt`:

``` bash
pip install -r requirements.txt
```

If it does not, install the packages required by the source code and
create a project-specific `requirements.txt`. Avoid blindly using a full
Anaconda `pip freeze` output because it may include unrelated packages.

### 4. Prepare the datasets

Follow the instructions in the Datasets section. Run the relevant
preprocessing notebook/script and confirm that the two processed split
files expected by `app.py` exist.

### 5. Start the dashboard

Run this from the directory containing `app.py`:

``` bash
python app.py
```

Open the local URL printed by Flask. If `app.py` is in a subfolder,
first change into that folder.

### 6. Real Wi-Fi mode

The experimental Wi-Fi mode requires Windows, Npcap, Scapy,
CICFlowMeter, and a supported capture interface. Install Npcap and
enable WinPcap API-compatible mode if required by the local setup.
Confirm that packet capture and PCAP-to-flow conversion work before
starting the dashboard mode.

Stop one monitoring mode before switching to the other. Only capture
traffic on networks and devices you are authorised to monitor.

## What should not be committed

Keep large or generated files out of the normal Git repository:

-   Raw CIC-IDS2018 and HIKARI-2021 data files.
-   Large generated `.pkl`, `.parquet`, and `.csv` data files.
-   PCAP and PCAPNG captures.
-   Temporary Wi-Fi flow exports and prediction logs.
-   Virtual environments, caches, and temporary files.

Commit source code, notebooks, documentation, small configuration files,
and small model artifacts needed by the project. If a large processed
artifact must be shared, use a trusted external storage location or Git
LFS and document the download process.

## Limitations

-   Results depend on the selected public datasets and their collection
    environments.
-   Benchmark performance does not guarantee equivalent performance on
    unseen enterprise networks.
-   The Real Wi-Fi mode is an experimental prototype, not a
    production-validated network sensor.
-   It captures traffic visible to the laptop interface, not necessarily
    all network traffic.
-   Real Wi-Fi predictions do not have ground-truth labels in the
    current prototype.
-   Robustness experiments use simulated feature perturbations rather
    than packet-level replay.
-   The current model predicts benign or malicious traffic and does not
    reliably identify a specific attack family.
-   Avoiding payload inspection improves privacy, but does not by itself
    establish compliance with every privacy regulation.

## Future work

-   Evaluate packet capture through a mirrored switch port or network
    tap.
-   Measure latency, throughput, packet loss, and long-term reliability.
-   Apply adversarial training using packet-padding and timing-modified
    traffic.
-   Conduct cross-dataset evaluation and domain adaptation.
-   Extend binary classification to validated multi-class attack
    classification.
-   Evaluate SHAP explanations with security analysts.

## Responsible use

This is an academic research prototype. A malicious prediction is an
indicator for further investigation, not proof that a device or flow is
malicious. Do not use it as the sole basis for blocking traffic or
taking action against a user or system. Capture traffic only where you
have permission.

## Dataset references

-   CSE-CIC-IDS2018: https://www.unb.ca/cic/datasets/ids-2018.html
-   HIKARI-2021: https://zenodo.org/records/6463389

Please cite the original dataset papers and software libraries according
to your institution's referencing requirements.

## Author

**Gihan S Kularathna**\
BSc (Hons) Computer Networks\
Faculty of Computing, NSBM Green University

------------------------------------------------------------------------

**Project title:** A Privacy-Preserving Framework for Malicious
Encrypted Traffic Detection Using Flow-Based Behavior Analysis and
Explainable AI (XAI)
