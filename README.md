# Pakistan Ecommerce Analysis

An interactive dashboard that shows why online orders in Pakistan get canceled and predicts which ones are at risk. Built on 408,782 orders from July 2016 to August 2018.

![Dashboard preview](preview.png)

## The problem

Orders worth **Rs 2.32B** were canceled, against **Rs 947M** completed. Stores often find out only after the sale is lost. This project shows where the money goes, which orders are risky, and what to fix first.

## What I found

- **Payment method matters most.** 12% of cash on delivery orders were canceled, against 68% for all other methods. The gap stays even for orders of similar size.
- **Many shoppers still wanted to buy.** 26% of canceled non-cash orders came from someone who completed another order the same day.
- **Big orders cost the most.** Orders above Rs 25,000 hold 66% of all canceled value.
- **November is the peak.** Two Novembers brought 38% of all sales.
- **A few buyers carry the store.** 10% of buyers made 73% of sales.

## How a store can fix it

1. If a payment fails, keep the order open and let the shopper retry or switch to another method.
2. Send a payment link by SMS or WhatsApp within minutes, and check every payment gateway weekly.
3. Call to confirm orders above Rs 25,000, because even cash on delivery often fails there.

## The dashboard

| Page | What it shows |
|---|---|
| Business Overview | Sales, orders, customers and cancellation rate |
| Sales & Customers | Categories, payment methods and buying habits |
| Cancellation Risk | Enter an order and get a low, medium or high risk result |
| Data Story | The findings in plain language, with recommendations |

## The model

A Random Forest, trained on older orders and tested on newer ones.

| Accuracy | Precision | Recall | ROC-AUC |
|---|---|---|---|
| 0.83 | 0.84 | 0.95 | 0.88 |

It catches most cancellations, but it also flags 47% of orders that would have completed. Use a high risk result to contact the customer, never to reject the order.

## Run it

1. Download "Pakistan's Largest E-Commerce Dataset" from Kaggle and save it in this folder as `Pakistan Largest Ecommerce Dataset.csv`.
2. Install the packages with `pip install -r requirements.txt`.
3. Run `data_analysis.ipynb` to create the cleaned data.
4. Start the dashboard with `streamlit run app.py`.

## Good to know

- The data does not record why an order was canceled, so the causes are read from patterns.
- After May 2018 almost no order is marked "complete", so sales look close to zero at the end.

## Built with

Python, Pandas, scikit-learn, Plotly, Streamlit, HTML and CSS
