
-- ============================================
-- TATA PLAY SUBSCRIBER RETENTION ANALYSIS
-- SQL QUERIES
-- ============================================


-- 1. Total subscribers
SELECT COUNT(*) AS total_subscribers
FROM subscribers;


-- 2. Churned subscribers
SELECT COUNT(*) AS churned_subscribers
FROM subscribers
WHERE churned = 1;


-- 3. Overall churn rate
SELECT
    ROUND(
        100.0 * SUM(churned) / COUNT(*), 2
    ) AS churn_rate_percentage
FROM subscribers;


-- 4. Subscribers by city
SELECT
    city,
    COUNT(*) AS subscriber_count
FROM subscribers
GROUP BY city
ORDER BY subscriber_count DESC;


-- 5. Churn rate by city
SELECT
    city,
    COUNT(*) AS total_subscribers,
    SUM(churned) AS churned_subscribers,
    ROUND(
        100.0 * SUM(churned) / COUNT(*), 2
    ) AS churn_rate_percentage
FROM subscribers
GROUP BY city
ORDER BY churn_rate_percentage DESC;


-- 6. Churn rate by subscription plan
SELECT
    p.plan_name,
    COUNT(*) AS total_subscribers,
    SUM(s.churned) AS churned_subscribers,
    ROUND(
        100.0 * SUM(s.churned) / COUNT(*), 2
    ) AS churn_rate_percentage
FROM subscribers s
JOIN plans p
    ON s.plan_id = p.plan_id
GROUP BY p.plan_name
ORDER BY churn_rate_percentage DESC;


-- 7. Churn by auto-renew status
SELECT
    auto_renew,
    COUNT(*) AS total_subscribers,
    SUM(churned) AS churned_subscribers,
    ROUND(
        100.0 * SUM(churned) / COUNT(*), 2
    ) AS churn_rate_percentage
FROM subscribers
GROUP BY auto_renew;


-- 8. Average monthly recharge by churn status
SELECT
    churned,
    ROUND(AVG(monthly_recharge_inr), 2)
        AS average_monthly_recharge_inr
FROM subscribers
GROUP BY churned;


-- 9. Subscribers with frequent support calls
SELECT
    subscriber_id,
    city,
    support_calls_90d,
    churned
FROM subscribers
WHERE support_calls_90d >= 3
ORDER BY support_calls_90d DESC;


-- 10. Monthly recharge revenue
SELECT
    strftime('%Y-%m', recharge_date) AS recharge_month,
    ROUND(SUM(amount_inr), 2) AS total_revenue_inr
FROM recharges
WHERE LOWER(status) = 'success'
GROUP BY recharge_month
ORDER BY recharge_month;


-- 11. Recharge success versus failure
SELECT
    status,
    COUNT(*) AS recharge_count
FROM recharges
GROUP BY status;


-- 12. Top 10 subscribers by successful recharge amount
SELECT
    subscriber_id,
    ROUND(SUM(amount_inr), 2) AS total_recharge_inr
FROM recharges
WHERE LOWER(status) = 'success'
GROUP BY subscriber_id
ORDER BY total_recharge_inr DESC
LIMIT 10;


-- 13. Revenue by recharge channel
SELECT
    channel,
    ROUND(SUM(amount_inr), 2) AS total_revenue_inr,
    COUNT(*) AS recharge_count
FROM recharges
WHERE LOWER(status) = 'success'
GROUP BY channel
ORDER BY total_revenue_inr DESC;


-- 14. Subscriber count by plan
SELECT
    p.plan_name,
    p.monthly_price_inr,
    COUNT(s.subscriber_id) AS subscriber_count
FROM plans p
LEFT JOIN subscribers s
    ON p.plan_id = s.plan_id
GROUP BY p.plan_id, p.plan_name, p.monthly_price_inr
ORDER BY subscriber_count DESC;
