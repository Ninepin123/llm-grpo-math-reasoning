# Results — local-qwen2.5-0.5b

Model: `Qwen/Qwen2.5-0.5B-Instruct` | eval on the first 500 GSM8K test questions (greedy, max 512 new tokens).

| Variant | Accuracy (lenient) | Strict accuracy (<answer> tag) | Format compliance | Avg completion tokens |
|---|---|---|---|---|
| base | 36.4% | 1.8% | 0.0% | 230 |
| sft | 33.2% | 33.2% | 99.8% | 93 |
| grpo | 36.8% | 36.8% | 100.0% | 97 |

*Accuracy (lenient)* counts an answer as correct when it can be extracted from the `<answer>` tag, the last `\boxed{...}` or the last number in the completion — math ability regardless of format. *Strict accuracy* additionally requires the `<answer>` tag, the format the prompt asks for and the GRPO rewards enforce.

## Accuracy comparison

![Accuracy comparison](accuracy_comparison.png)

## Training curves

![SFT loss curve](sft_loss_curve.png)
![GRPO reward curves](grpo_curves.png)
- Full log history: [`sft_log_history.json`](sft_log_history.json)
- Full log history: [`grpo_log_history.json`](grpo_log_history.json)

## Training summaries

**SFT** — model `Qwen/Qwen2.5-0.5B-Instruct`, dtype `bf16`
- runtime: 751.8 s | peak GPU memory: 3.091 GB
- trainable parameters: 8,798,208 (1.75% of 502,830,976)
- key hyperparameters: `{"max_steps": null, "num_train_epochs": 1, "per_device_train_batch_size": 4, "gradient_accumulation_steps": 4, "learning_rate": 0.0001, "max_length": 768, "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "lora_target_modules": "all-linear"}`

**GRPO** — model `Qwen/Qwen2.5-0.5B-Instruct`, dtype `bf16`
- runtime: 6969.5 s | peak GPU memory: 5.515 GB
- trainable parameters: 8,798,208 (1.75% of 502,830,976)
- key hyperparameters: `{"max_steps": 250, "num_generations": 4, "per_device_train_batch_size": 8, "gradient_accumulation_steps": 2, "generation_batch_size": null, "max_completion_length": 320, "learning_rate": 2e-05, "beta": 0.04, "temperature": 0.9, "reward_weights": [1.0, 1.0, 1.0], "loss_type": "dapo", "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "lora_target_modules": "all-linear"}`

## Examples: base wrong, GRPO right (lenient scoring)
### Example 1

**Question**

James decides to run 3 sprints 3 times a week.  He runs 60 meters each sprint.  How many total meters does he run a week?

**Base output (wrong, gold `540`)**

```
To determine how many total meters James runs in a week, we need to follow these steps:

1. Calculate the distance James runs in one sprint.
2. Multiply that distance by the number of sprints he runs per week.

First, let's find out how far James runs in one sprint:
\[ \text{Distance per sprint} = 60 \text{ meters} \]

Next, we multiply this distance by the number of sprints he runs per week:
\[ \text{Total distance per week} = 60 \text{ meters/sprint} \times 3 \text{ sprints/week} \]
\[ \text{Total distance per week} = 180 \text{ meters} \]

So, the total distance James runs in a week is:
\[ \boxed{180} \]
```

**GRPO output (correct)**

```
<think>
He runs 3*3=9 sprints per week
So he runs 9*60=540 meters in a week
</think>
<answer>540</answer>
```

### Example 2

**Question**

Toula went to the bakery and bought various types of pastries. She bought 3 dozen donuts which cost $68 per dozen, 2 dozen mini cupcakes which cost $80 per dozen, and 6 dozen mini cheesecakes for $55 per dozen. How much was the total cost?

**Base output (wrong, gold `694`)**

```
To find the total cost, we need to calculate the cost of each type of pastry separately and then sum them up.

1. **Donuts:**
   - Number of dozens: 3
   - Cost per dozen: $68
   - Total cost = \( 3 \times 68 \)

2. **Mini Cupcakes:**
   - Number of dozens: 2
   - Cost per dozen: $80
   - Total cost = \( 2 \times 80 \)

3. **Mini Cheesecakes:**
   - Number of dozens: 6
   - Cost per dozen: $55
   - Total cost = \( 6 \times 55 \)

Now, let's calculate these values:

- Donuts:
  \[
  3 \times 68 = 204
  \]

- Mini Cupcakes:
  \[
  2 \times 80 = 160
  \]

- Mini Cheesecakes:
  \[
  6 \times 55 = 330
  \]

Finally, add all the costs together to get the total cost:

\[
204 + 160 + 330 = 794
\]

So, the total cost is $794.
```

**GRPO output (correct)**

```
<think>
The total cost of the donuts is 3*68=204 dollars.
The total cost of the cupcakes is 2*80=160 dollars.
The total cost of the cheesecakes is 6*55=330 dollars.
Therefore, the total cost of all the items is 204+160+330=$694 dollars.
</think>
<answer>694</answer>
```

### Example 3

**Question**

Two trains leave San Rafael at the same time. They begin traveling westward, both traveling for 80 miles. The next day, they travel northwards, covering 150 miles. What's the distance covered by each train in the two days?

**Base output (wrong, gold `230`)**

```
To determine the distance covered by each train over the two days, we need to consider the following:

1. **First Day:**
   - Both trains start from the same point.
   - They travel westward for 80 miles.

2. **Second Day:**
   - Each train travels northward for 150 miles.

Since the problem does not specify any initial difference in their starting positions or speeds, we can assume that the trains started at the same point and traveled at constant speeds.

Let \( d \) be the distance each train covers on the first day (westward).

The total distance covered by each train on the second day is given as 150 miles.

Therefore, the distance covered by each train on the first day is:
\[ d = 80 \text{ miles} \]

And the distance covered by each train on the second day is:
\[ 150 \text{ miles} \]

So, the distances covered by each train in the two days are:
- Train 1: 80 miles
- Train 2: 150 miles

Thus, the final answer is:
\[
\boxed{80 \text{ miles}, 150 \text{ miles}}
\]
```

**GRPO output (correct)**

```
<think>
The first train travels 80 miles westward and then 150 miles northward, so it covers a total of 80 + 150 = 230 miles.
The second train also travels 80 miles westward and then 150 miles northward, so it covers a total of 80 + 150 = 230 miles.
</think>
<answer>230</answer>
```
