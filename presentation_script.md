# Presentation Script — The Middle Income Trap in Cambodia (~5–6 minutes)

Research question: **How long could Cambodia take to reach upper-middle income, and what could slow it down?**
Tone: Casual, natural student speech (simple words, classroom-safe slang), mixing slide callouts with extra explanation.

---

## Slide 1: Introduction (~40 sec)
"Hey everyone! So for my Final Math for AI project, I looked at **the Middle Income Trap in Cambodia** — specifically asking two connected questions: *how long could Cambodia take to reach upper-middle income, and what could slow it down?*

Quick refresher on the middle-income trap: it's when a country grows super fast early on, reaches middle income, and then slows down instead of climbing higher.

Right now in **2025**, Cambodia's income per person is **$2,750**. The World Bank's 2025 upper-middle income threshold is **$4,636** — so Cambodia has a **$1,886** gap left to close. I also kept Vietnam and Thailand in the charts as comparison lines and extra data for my models."

---

## Slide 2: Problem & Objectives (~35 sec)
"Here's why closing that gap isn't automatic. Even as Cambodia's income grows, the upper-middle threshold moves up with inflation too — so if growth slows down, the finish line gets further away fast.

To study this properly, I set five goals: clean World Bank data from 1995 to 2025, build interactive catch-up scenarios — not forecasts, just what-if scenarios — check five indicators linked to slower growth, train Ridge and Decision Tree models with Breadth-First Search across all 31 indicator sets, and evaluate everything once on 2019 to 2025 before putting it on a live Streamlit dashboard."

---

## Slide 3: Dataset (~40 sec)
"All the data comes from the **World Bank's World Development Indicators**, via Gapminder's GitHub. After filtering to Cambodia, Vietnam, and Thailand from 1995 to 2025, we get **93 clean rows** and zero duplicates.

One super important detail here: for the income catch-up scenarios, I use **GNI per capita in current US dollars**, because the **$4,636** threshold is also in current US dollars. For the AI models, I predict **next year's real GDP growth** using five indicators: GDP growth, manufacturing, agriculture, investment, and foreign investment — FDI. I do **not** plug the GDP growth predictions into the income scenario formula, because GDP growth is after inflation while the income numbers are in current US dollars."

---

## Slide 4: Tools (~30 sec)
"Here's the toolkit. **Python and pandas** handle cleaning and gap checks in `clean.py`. Then `projection.py` runs the exact log formula for years to catch up — and prints `'never catches up'` anytime income growth is less than or equal to target growth. For machine learning, **scikit-learn** runs Ridge with StandardScaler and a depth-2 Decision Tree, paired with a custom **Breadth-First Search** over all 31 indicator combinations. Finally, **Plotly, Streamlit, and GitHub** turn it into an interactive web app."

---

## Slide 5: Cleaning & Analysis (~50 sec)
"When I reshaped the raw file to a wide table, I found literally **only one gap**: Vietnam's manufacturing share is missing from **1995 to 2004**. Instead of guessing ten missing years, I left that gap blank in charts and used the **80 complete rows** for modeling so all 31 BFS sets are tested fairly.

Before building scenarios, I checked Cambodia's real past income growth in current US dollars: **8.79%** a year since 2005, **6.76%** since 2015, and **6.05%** since 2020 — notice it's gradually cooling down.

For the models, I split strictly by time — train up to **2012**, pick best features on **2013 to 2018**, and test once on **2019 to 2025**. In validation, the average-growth baseline (**5.83%**) had an error of **1.93**. Using all 5 features actually hurt the Decision Tree (**2.28**). Once BFS searched all 31 sets, **two-feature** models won big: Ridge hit **1.00** with **GDP growth + FDI**, and Decision Tree hit **1.19** with **Agriculture + Investment**."

---

## Slide 6: Dashboard (~35 sec)
"Everything lives in my live **Streamlit dashboard**, laid out in six clear sections from top to bottom. First, you see Cambodia's income today, the target, and the **$1,886** gap. Second, the three-country income chart with the **$4,636** line labelled **'2025 threshold'**. Third, interactive sliders for income growth and target growth that update the years — or say `'never catches up'` — and redraw the scenario chart live. Fourth, the fast, middle, and slow scenario table. Fifth, all five slowdown-risk charts. And sixth, the model errors and BFS search results."

---

## Slide 7: Findings (~55 sec)
"Alright, let's look at the actual numbers. Assuming the threshold rises **2.0%** a year with inflation: in the **Fast** scenario matching Cambodia's 2005–2025 pace (**8.79%**), it takes **8.1 years** — around **2033**. In the **Middle** scenario matching the 2015–2025 pace (**6.76%**), it takes **11.5 years** — around **2036**. In the **Slow** scenario at **4.0%**, it stretches all the way to **26.9 years** — **2052**. And at **2.0% or less**, it **never catches up**.

Now for what could slow it down. Cambodia's non-COVID GDP growth already cooled from **7.97%** in 2013–2018 to **5.89%** in 2019–2025, and Cambodia depends heavily on **FDI** (**9.7%** of GDP) and **investment** (**31.5%**).

On the one-time **2019–2025** final test, **Ridge (GDP growth + FDI)** beat the baseline overall (**2.41** vs **3.05**) and in normal years (**1.43** vs **1.97**). Almost all the big misses happened in **2020** — Cambodia dropped **-3.56%** when Ridge predicted **+7.21%** — showing that past economic numbers cannot predict a sudden global shock like COVID."

---

## Slide 8: Conclusion (~45 sec)
"So, wrapping up: at its recent 10-year income pace (**6.76%/yr**) against a **2.0%** rising threshold, Cambodia could reach upper-middle income in about **11.5 years (~2036)** — or **8.1 years** if it returns to its faster 20-year pace, versus **26.9 years** if growth slows to **4.0%**.

What could slow it down? Slower baseline growth (already down from **7.97%** to **5.89%** outside COVID), a drop in **FDI** or **investment** — the exact indicators linked to next-year growth in our BFS models — sudden external shocks like pandemics, or faster inflation lifting the target line.

Quick reality check on limits: these models **predict** growth rather than prove what drives it, and we didn't include education, R&D, or export sophistication yet — those are great next steps. I've also noted AI assistance clearly in the repo, and every single number comes directly from World Bank data. Thanks everyone — happy to take questions!"
