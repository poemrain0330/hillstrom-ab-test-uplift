-- =====================================================================
-- Hillstrom 电商营销触达 A/B/n 实验 SQL 分析脚本 (SQLite / 标准 ANSI SQL)
-- 数据集: MineThatData E-Mail Analytics (N = 64,000)
-- =====================================================================

-- 1. 核心漏斗指标总览（按实验分组）
-- 计算各组样本量、占比、访问率(Visit Rate)、下单转化率(CVR)、
-- 进店转化率(Click-to-Order)、人均消费额(ARPU)与客单价(AOV)
SELECT
    segment,
    COUNT(*) AS users,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS user_share_pct,
    SUM(visit) AS visits,
    ROUND(100.0 * AVG(visit), 3) AS visit_rate_pct,
    SUM(conversion) AS orders,
    ROUND(100.0 * AVG(conversion), 3) AS cvr_pct,
    ROUND(100.0 * SUM(conversion) / NULLIF(SUM(visit), 0), 3) AS click_to_order_pct,
    ROUND(SUM(spend), 2) AS total_gmv,
    ROUND(AVG(spend), 4) AS arpu,
    ROUND(SUM(spend) / NULLIF(SUM(conversion), 0), 2) AS aov
FROM hillstrom_clean
GROUP BY segment
ORDER BY arpu DESC;


-- 2. 实验前协变量平衡性初筛（模拟 AA 分布核查）
SELECT
    segment,
    ROUND(AVG(recency), 4) AS avg_recency,
    ROUND(AVG(history), 2) AS avg_history_spend,
    ROUND(100.0 * AVG(mens), 2) AS pct_hist_mens,
    ROUND(100.0 * AVG(womens), 2) AS pct_hist_womens,
    ROUND(100.0 * AVG(newbie), 2) AS pct_newbie,
    ROUND(100.0 * AVG(CASE WHEN channel = 'Web' THEN 1 ELSE 0 END), 2) AS pct_web,
    ROUND(100.0 * AVG(CASE WHEN channel = 'Phone' THEN 1 ELSE 0 END), 2) AS pct_phone,
    ROUND(100.0 * AVG(CASE WHEN channel = 'Multichannel' THEN 1 ELSE 0 END), 2) AS pct_multichannel
FROM hillstrom_clean
GROUP BY segment;


-- 3. 历史品类偏好 x 实验组交叉分析（验证“内容-人群匹配度”）
WITH base AS (
    SELECT
        CASE
            WHEN mens = 1 AND womens = 0 THEN 'Mens_Only'
            WHEN mens = 0 AND womens = 1 THEN 'Womens_Only'
            ELSE 'Both_Categories'
        END AS category_affinity,
        segment,
        visit,
        conversion,
        spend
    FROM hillstrom_clean
)
SELECT
    category_affinity,
    segment,
    COUNT(*) AS users,
    ROUND(100.0 * AVG(visit), 2) AS visit_rate_pct,
    ROUND(100.0 * AVG(conversion), 3) AS cvr_pct,
    ROUND(AVG(spend), 3) AS arpu
FROM base
GROUP BY category_affinity, segment
ORDER BY category_affinity, segment;


-- 4. 新老客 (newbie) x 历史购买渠道 (channel) 异质性下钻
SELECT
    CASE WHEN newbie = 1 THEN 'Newbie' ELSE 'Returning' END AS customer_type,
    channel,
    segment,
    COUNT(*) AS users,
    ROUND(100.0 * AVG(visit), 2) AS visit_rate_pct,
    ROUND(100.0 * AVG(conversion), 3) AS cvr_pct,
    ROUND(AVG(spend), 3) AS arpu
FROM hillstrom_clean
GROUP BY customer_type, channel, segment
ORDER BY customer_type, channel, segment;


-- 5. RFM（近购周期 x 历史消费层级）运营分层与增量测算
WITH rfm_seg AS (
    SELECT
        CASE
            WHEN recency <= 3 THEN '1_Recent(1-3M)'
            WHEN recency <= 6 THEN '2_Warm(4-6M)'
            WHEN recency <= 9 THEN '3_Cooling(7-9M)'
            ELSE '4_Dormant(10-12M)'
        END AS recency_tier,
        CASE
            WHEN history < 100 THEN 'Low(<$100)'
            WHEN history < 350 THEN 'Mid($100-$350)'
            ELSE 'High($350+)'
        END AS monetary_tier,
        segment,
        visit,
        conversion,
        spend
    FROM hillstrom_clean
)
SELECT
    recency_tier,
    monetary_tier,
    COUNT(*) AS total_users,
    ROUND(100.0 * AVG(CASE WHEN segment = 'Mens E-Mail' THEN visit END)
        - 100.0 * AVG(CASE WHEN segment = 'No E-Mail' THEN visit END), 2) AS mens_visit_lift_pp,
    ROUND(100.0 * AVG(CASE WHEN segment = 'Womens E-Mail' THEN visit END)
        - 100.0 * AVG(CASE WHEN segment = 'No E-Mail' THEN visit END), 2) AS womens_visit_lift_pp,
    ROUND(AVG(CASE WHEN segment = 'Mens E-Mail' THEN spend END)
        - AVG(CASE WHEN segment = 'No E-Mail' THEN spend END), 3) AS mens_arpu_lift,
    ROUND(AVG(CASE WHEN segment = 'Womens E-Mail' THEN spend END)
        - AVG(CASE WHEN segment = 'No E-Mail' THEN spend END), 3) AS womens_arpu_lift
FROM rfm_seg
GROUP BY recency_tier, monetary_tier
ORDER BY recency_tier, monetary_tier;
