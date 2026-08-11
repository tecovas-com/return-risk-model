-- =============================================================================
-- RETURN PROPENSITY — FEATURE TESTING [CatBoost optimized revision]
-- Target warehouse: tecovas-prod-edw.core
-- This query extracts the most recent week of order lines to score with the return propensity model for proof of concept.
-- =============================================================================

DECLARE history_start  DATE  DEFAULT DATE_SUB(CURRENT_DATE(), INTERVAL 3 YEAR);

WITH
-- 1) Collapse transaction events to one row per order line --------------------
line_base AS (
  SELECT
    o.shopify_order_line_id,
    ANY_VALUE(o.shopify_order_id)        AS shopify_order_id,
    ANY_VALUE(o.shopify_customer_id)     AS shopify_customer_id,
    ANY_VALUE(o.order_created_date)      AS order_created_date,
    ANY_VALUE(o.channel_type)            AS channel_type,
    ANY_VALUE(o.merchandise_department)  AS merchandise_department,
    ANY_VALUE(o.style)                   AS style,
    ANY_VALUE(o.color)                   AS color,
    ANY_VALUE(o.material)                AS material,
    ANY_VALUE(o.toe_shape)               AS toe_shape,
    ANY_VALUE(o.size)                    AS size,
    ANY_VALUE(o.width)                   AS width,
    ANY_VALUE(o.store_name)              AS store_name,
    SUM(o.gross_product_quantity)        AS gross_qty,
    SUM(o.return_quantity)               AS return_qty,
    SUM(o.exchanged_quantity)            AS exchanged_qty,
    SUM(o.gross_sales_amount)            AS gross_sales_amount,
    ABS(SUM(o.discounts))                AS discount_amount
  FROM `tecovas-prod-edw.core.orders` o
  WHERE o.order_created_date >= history_start
    AND channel_type != 'Corporate Sales'
    AND channel_type != 'Wholesale'
    AND channel_type != 'Event'
    AND gross_product_quantity > 0 -- drop shipping/adjustment lines
  GROUP BY o.shopify_order_line_id
),

-- 4) Order-level aggregates --------------------------------------------------
order_agg AS (
  SELECT
    shopify_order_id,
    ANY_VALUE(shopify_customer_id)        AS shopify_customer_id,
    ANY_VALUE(order_created_date)         AS order_created_date,
    COUNT(DISTINCT shopify_order_line_id) AS cart_size,
    COUNT(DISTINCT style)                 AS style_cart_size,
    SUM(gross_sales_amount)               AS order_value,
    SUM(gross_qty)                        AS order_gross_qty,
    SUM(return_qty)                       AS order_return_qty,
    SUM(exchanged_qty)                    AS order_exchanged_qty
  FROM line_base
  GROUP BY shopify_order_id
),

-- 5) Bracketing --------------------------------------------------------------
-- size bracketing: # of size/width combos of the same style+color in the order
size_bracket AS (
  SELECT shopify_order_id, style, color,
         COUNT(DISTINCT CONCAT(CAST(size AS STRING), '-', CAST(width AS STRING))) AS size_bracket_count
  FROM line_base
  GROUP BY shopify_order_id, style, color
),
-- color bracketing: # of colors of the same style+size+width in the order
color_bracket AS (
  SELECT shopify_order_id, style, size, width,
         COUNT(DISTINCT color) AS color_bracket_count
  FROM line_base
  GROUP BY shopify_order_id, style, size, width
),

-- 6) Customer history (point-in-time, 3y lookback, STRICTLY earlier days) -----
cust_orders AS (
  SELECT
    shopify_customer_id,
    shopify_order_id,
    order_created_date,
    UNIX_DATE(order_created_date)                          AS day_num,
    order_gross_qty,
    order_return_qty,
    order_exchanged_qty,
    CASE WHEN order_return_qty > 0 THEN 1 ELSE 0 END       AS order_returned
  FROM order_agg
),
cust_hist AS (
  SELECT
    shopify_order_id,
    COALESCE(COUNT(*)                 OVER w, 0) AS prior_orders,
    COALESCE(SUM(order_returned)      OVER w, 0) AS prior_returns,
    COALESCE(SUM(order_gross_qty)     OVER w, 0) AS prior_units,
    COALESCE(SUM(order_return_qty)    OVER w, 0) AS prior_return_units,
    COALESCE(SUM(order_exchanged_qty) OVER w, 0) AS prior_exchanges,
    MIN(order_created_date) OVER w AS earliest_prior_order_date
  FROM cust_orders
  WINDOW w AS (
    PARTITION BY shopify_customer_id
    ORDER BY day_num
    RANGE BETWEEN 1095 PRECEDING AND 1 PRECEDING   -- ~3 years, excludes current day
  )
)

-- 7) Assemble, filter to labeled window, sample ------------------------------
SELECT
  -- keys / reference (NOT model features — drop before training) -------------
  lb.shopify_order_line_id,
  lb.shopify_order_id,
  lb.shopify_customer_id,
  lb.order_created_date,
  lb.channel_type,

  -- order context ------------------------------------------------------------
  oa.cart_size,                                                       -- numeric
  oa.style_cart_size,                                                 -- numeric
  oa.order_value,                                                     -- numeric
  lb.discount_amount,                                                 -- numeric: absolute $ off (validate: order-time only)
  SAFE_DIVIDE(lb.discount_amount, NULLIF(lb.gross_sales_amount, 0))   AS discount_rate,  -- numeric; scale-invariant
  SAFE_DIVIDE(lb.gross_sales_amount, NULLIF(lb.gross_qty, 0))         AS unit_price,     -- numeric
  EXTRACT(MONTH     FROM lb.order_created_date)                       AS order_month,    -- CATEGORICAL (1-12; seasonality)
  EXTRACT(DAYOFWEEK FROM lb.order_created_date)                       AS order_dow,      -- CATEGORICAL (BQ: 1=Sun..7=Sat)

  -- product / fit signals (RAW categoricals) ---------------------------------
  lb.style,                          -- CATEGORICAL
  lb.color,                          -- CATEGORICAL
  lb.material,                       -- CATEGORICAL
  lb.merchandise_department,         -- CATEGORICAL
  lb.size,                           -- CATEGORICAL (with width + department, replaces fit_te)
  lb.width,                          -- CATEGORICAL
  lb.toe_shape,                      -- CATEGORICAL (footwear; NULL elsewhere)
  lb.store_name,                     -- CATEGORICAL (mostly retail signal, but eComm orders Website label and (Not Provided) label with varying return rates)

  -- customer history (point-in-time) -----------------------------------------
  ch.prior_orders,                                                    -- numeric
  ch.prior_returns,                                                   -- numeric
  ch.prior_exchanges,                                                 -- numeric
  SAFE_DIVIDE(ch.prior_return_units, NULLIF(ch.prior_units, 0))       AS prior_return_rate,  -- numeric
  CAST(ch.prior_orders = 0 AS INT64)                                  AS is_new_customer,    -- numeric flag (cold-start)
  DATE_DIFF(lb.order_created_date, ch.earliest_prior_order_date, DAY)      AS customer_tenure_days,

  -- behavioral (order composition) -------------------------------------------
  sb.size_bracket_count,                                              -- numeric
  cb.color_bracket_count                                              -- numeric

FROM line_base lb
JOIN order_agg     oa ON lb.shopify_order_id      = oa.shopify_order_id
JOIN cust_hist     ch ON lb.shopify_order_id      = ch.shopify_order_id
JOIN size_bracket  sb ON lb.shopify_order_id      = sb.shopify_order_id
                     AND lb.style = sb.style AND lb.color = sb.color
JOIN color_bracket cb ON lb.shopify_order_id      = cb.shopify_order_id
                     AND lb.style = cb.style AND lb.size = cb.size AND lb.width = cb.width

WHERE lb.order_created_date BETWEEN DATE_SUB(CURRENT_DATE(), INTERVAL 1 WEEK) AND CURRENT_DATE()

ORDER BY lb.order_created_date DESC, shopify_order_id DESC  -- most recent first (for POC labeling)
LIMIT 5000
;
