-- =============================================================================
-- Return Propensity Model — SCORING feature extract
-- Source: `tecovas-prod-edw.core.orders`   Grain: one row per order line
-- Consumed by: scripts/build.py (live scoring)
-- =============================================================================
-- Identical feature logic to train_features.sql, but UNLABELED and windowed to
-- recent orders. There is no 90-day maturity filter here: we score fresh order
-- lines precisely because their outcome is not yet known.
--
-- Feature parity with training is required — any change here must be mirrored in
-- train_features.sql or scores will drift from what the model learned.
--
-- Parameters:
--   @lookback_days (INT64) — score order lines created within this many days.
--   @row_limit     (INT64) — safety cap on rows returned.
-- =============================================================================

DECLARE history_start DATE DEFAULT DATE_SUB(CURRENT_DATE(), INTERVAL 3 YEAR);  -- customer-history lookback floor

WITH
-- One row per order line (no label needed for scoring).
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
    AND o.channel_type NOT IN ('Corporate Sales', 'Wholesale', 'Event')
    -- 2026-08-11 LABEL FIX (train/serve parity): restored the original line filters
    -- from the validated 2026-06-24 extract, matching sql/train_features.sql.
    -- This file previously carried `gross_product_quantity > 0` under the same
    -- "drop shipping lines" intent. That predicate is NOT equivalent: returns and
    -- exchanges are booked as SEPARATE rows carrying zero gross quantity, so it
    -- deleted every return/exchange event from line_base. There is no label here,
    -- but cust_hist below is built from these rows -- so prior_returns,
    -- prior_return_units and prior_return_rate were all scored as 0/NULL while the
    -- model was TRAINED on their real values. That is silent train/serve skew.
    -- Keep this filter identical to sql/train_features.sql.
    AND o.gross_shipping_revenue = 0   -- drop shipping lines (keeps return events)
    AND o.shopify_customer_id > 0      -- drop guest / unattributed orders
  GROUP BY o.shopify_order_line_id
),

-- Order-level aggregates.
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

-- Bracketing: how many size/width combos of the same style+color are in the order.
size_bracket AS (
  SELECT shopify_order_id, style, color,
         COUNT(DISTINCT CONCAT(CAST(size AS STRING), '-', CAST(width AS STRING))) AS size_bracket_count
  FROM line_base
  GROUP BY shopify_order_id, style, color
),
-- Bracketing: how many colors of the same style+size+width are in the order.
color_bracket AS (
  SELECT shopify_order_id, style, size, width,
         COUNT(DISTINCT color) AS color_bracket_count
  FROM line_base
  GROUP BY shopify_order_id, style, size, width
),

-- Customer history (point-in-time, 3-year lookback, STRICTLY earlier days only).
cust_orders AS (
  SELECT
    shopify_customer_id,
    shopify_order_id,
    order_created_date,
    UNIX_DATE(order_created_date)                    AS day_num,
    order_gross_qty,
    order_return_qty,
    order_exchanged_qty,
    CASE WHEN order_return_qty > 0 THEN 1 ELSE 0 END AS order_returned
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
    MIN(order_created_date)           OVER w      AS earliest_prior_order_date
  FROM cust_orders
  WINDOW w AS (
    PARTITION BY shopify_customer_id
    ORDER BY day_num
    RANGE BETWEEN 1095 PRECEDING AND 1 PRECEDING   -- ~3 years, excludes the current day
  )
)

SELECT
  -- keys / reference (carried through to the scored output) ------------------
  lb.shopify_order_line_id,
  lb.shopify_order_id,
  lb.shopify_customer_id,
  lb.order_created_date,
  lb.channel_type,                                                   -- routing key (not a model feature)

  -- order context (numeric) --------------------------------------------------
  oa.cart_size,
  oa.style_cart_size,
  oa.order_value,
  lb.discount_amount,
  SAFE_DIVIDE(lb.discount_amount, NULLIF(lb.gross_sales_amount, 0)) AS discount_rate,
  SAFE_DIVIDE(lb.gross_sales_amount, NULLIF(lb.gross_qty, 0))       AS unit_price,
  EXTRACT(MONTH     FROM lb.order_created_date)                    AS order_month,   -- categorical (1-12)
  EXTRACT(DAYOFWEEK FROM lb.order_created_date)                    AS order_dow,     -- categorical (1=Sun..7=Sat)

  -- product / fit signals (raw categoricals) ---------------------------------
  lb.style,
  lb.color,
  lb.material,
  lb.merchandise_department,
  lb.size,
  lb.width,
  lb.toe_shape,                                                      -- footwear only; NULL elsewhere
  lb.store_name,

  -- customer history (point-in-time, numeric) --------------------------------
  ch.prior_orders,
  ch.prior_returns,
  ch.prior_exchanges,
  SAFE_DIVIDE(ch.prior_return_units, NULLIF(ch.prior_units, 0))    AS prior_return_rate,
  CAST(ch.prior_orders = 0 AS INT64)                              AS is_new_customer,
  DATE_DIFF(lb.order_created_date, ch.earliest_prior_order_date, DAY) AS customer_tenure_days,

  -- order composition (numeric) ----------------------------------------------
  sb.size_bracket_count,
  cb.color_bracket_count

FROM line_base lb
JOIN order_agg     oa ON lb.shopify_order_id = oa.shopify_order_id
JOIN cust_hist     ch ON lb.shopify_order_id = ch.shopify_order_id
JOIN size_bracket  sb ON lb.shopify_order_id = sb.shopify_order_id
                     AND lb.style = sb.style AND lb.color = sb.color
JOIN color_bracket cb ON lb.shopify_order_id = cb.shopify_order_id
                     AND lb.style = cb.style AND lb.size = cb.size AND lb.width = cb.width

WHERE lb.order_created_date >= DATE_SUB(CURRENT_DATE(), INTERVAL @lookback_days DAY)

ORDER BY lb.order_created_date DESC, lb.shopify_order_id DESC
LIMIT @row_limit;
