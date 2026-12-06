-- Q1: successful recharge revenue by plan
SELECT p.plan_name, SUM(r.amount_inr) AS revenue_inr,
       AVG(r.amount_inr) AS avg_recharge_inr,
       COUNT(DISTINCT s.subscriber_id) AS subscribers
FROM recharges r
JOIN subscribers s ON s.subscriber_id = r.subscriber_id
JOIN plans p ON p.plan_id = s.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY revenue_inr DESC;

-- Q2: subscribers with no successful recharge
SELECT s.subscriber_id, s.tenure_months
FROM subscribers s
LEFT JOIN recharges r ON r.subscriber_id=s.subscriber_id AND r.status='success'
WHERE r.recharge_id IS NULL;

-- Q3: ranks within city and ROW_NUMBER tie-breaks by subscriber_id
WITH totals AS (
 SELECT s.city, s.subscriber_id, SUM(r.amount_inr) AS total
 FROM subscribers s JOIN recharges r ON r.subscriber_id=s.subscriber_id
 WHERE r.status='success' GROUP BY s.city,s.subscriber_id
)
SELECT city, subscriber_id, total,
 RANK() OVER(PARTITION BY city ORDER BY total DESC) AS rnk,
 DENSE_RANK() OVER(PARTITION BY city ORDER BY total DESC) AS dense_rnk,
 ROW_NUMBER() OVER(PARTITION BY city ORDER BY total DESC, subscriber_id) AS row_num
FROM totals ORDER BY city, row_num;

-- Q4: running successful-recharge total for TP00010
SELECT recharge_id, recharge_date, amount_inr,
 SUM(amount_inr) OVER(ORDER BY recharge_date, recharge_id ROWS UNBOUNDED PRECEDING) AS running_total
FROM recharges WHERE subscriber_id='TP00010' AND status='success'
ORDER BY recharge_date, recharge_id;
