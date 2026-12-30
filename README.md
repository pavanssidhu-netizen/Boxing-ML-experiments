[WIP: 2026-12-30]
# Inspiration
Boxing analysis is inherently bias - people favour fighters of which they know the teams of and appreciate the style of among many other factors. 

Additionally with the high levels of context around predicting fights, traditional approaches
This project seeks to provide a locally hosted solution with the utilisation of open-source machine learning models to produce fight predictions and post-fight analysis based on both fight footage and pre-fight content available from various social media platforms to predict not only based on in-ring evidence but how the outside factors may impact coming in.

# Existing Approaches
There are strong existing attempts and documentation of similar tactical commentary and boxing analysis

Some elements we can derive from these:
- Approach to video-to-data flow and accuracy of the conversion of fights into data (e.g. how often do widely adopted people-tracking Python modules pick up left hooks)
- Identifying the unique characteristics of boxing - this allows us to identify what elements are unique to our problem and what we can take from other fields
- Data volume for training and setups required

# Project Structure
## Desired Output
To avoid the effects of over-engineering, the project design starts from our desired outcome:

Predictions:
- Fighter style match-up analysis - how the exchanges will look
- How each fighter may change for this fight based on prior performance indicators (e.g. fight magnitude, level of adjustments shown etc.)
- Categories where each fighter excels 
- Final outcome and confidence level

Post fight analysis:
- Fight scoring
- Difference in fighter approach and performance from previous fights
- Who won the exchanges / controlled the fight round by round and why, separating individual mistakes and chaos from methodoical mistakes or strengths
- Gameplan analysis versus fighter limitations
- How this changes the view of each fighter going forward

These categories may themselves be imposing human structure and approach and analysis to predictions, however this provides the directional output style for the program and can be iterated on.

## System Design
### 1 - Data Consumption and Database


### 2 - Model Choice

### 3 - Harness Design
We shall test both a singular model approach and a distributed model approach

### 4 - Self-improvement
#### 4.1 RSI Harness
Having a self-iteration based on evals of our harness
#### 4.2 Frontier Model Evaluation Approach

### 5 - Computer Specs

### 6 - Output Refining

# Feedback Loop and Next Steps

# References
## Repositories
https://github.com/gouba2333/BoxingWeb
## Papers
https://arxiv.org/pdf/2601.11492
https://arxiv.org/pdf/2604.04419
