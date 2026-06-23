-- =============================================================================
-- RETURN PROPENSITY — FEATURE EXTRACTION [CatBoost native-categorical revision]
-- Target warehouse: tecovas-prod-edw.core
-- =============================================================================
-- MODELING NOTES:
--   * This query emits RAW categorical columns (NOT target encodings). CatBoost has
--     native categorical handling, and feeding them raw categoricals
--     is strictly better than pre-encoding:
--       - CatBoost: pass these columns in `cat_features`. It applies ordered target
--         statistics internally, which is leakage-safe by construction and generally
--         stronger than a manual smoothed target encoding.
--       - For high-cardinality columns (style, customer_state, color), tune LGBM's
--         `max_cat_threshold`, `cat_smooth`, and `min_data_per_group` to control
--         overfitting; CatBoost is robust to these out of the box.
--   * If you ever run XGBoost on this matrix you MUST set enable_categorical=True and
--     cast the raw columns to `category` — XGBoost has no implicit categorical handling.
--   * Categorical columns emitted: channel_type, merchandise_department, style, color,
--     material, toe_shape (footwear-only; NULL elsewhere), customer_state, size, width,
--     order_month, order_dow. NULLs are fine — both libraries treat missing as its own
--     category.
-- =============================================================================
-- VERSION 5.0.4:
--  * REMOVED shipping_state from customer_shipments (post-fulfillment, keyed by order, NULL until an order ships).
--  * line_ctx CTE removed: query now only uses line_base (order-line-level) and joins to order_agg, cust_hist, size_bracket, and color_bracket. 
--    This is a simplification of the SQL that does not materially change the feature logic.
-- VERSION 5.0.3:
--  * ADDED order_value (gross_sales_amount by cart) as a numeric feature.
--  * Version 5.0.2 was scrapped due to the removal of two features that, upon further analysis, were found to have non-trivial predictive value and business relevance.
--  * REMOVED prior_kept_same_size and days_since_last_order ENTIRELY (5.0.1 dropped them only at the Python layer; they still lived in the SQL). 
--    The kept_size_hist CTE and its join are deleted, and most_recent_prior_order_date is dropped from cust_hist.
--  * Some small organizational changes to the SQL for clarity, but no material changes to the feature logic beyond the re-addition of the removed features.
-- VERSION 5.0.1:
--  * This version provides no major changes to the feature extraction logic, but the Python 
--    script splits the data by channel and trains separate models for retail vs eComm, allowing 
--    for channel-specific feature importance and patterns. The `channel_type` column is removed 
--    as a feature and handled as a partition key instead. 
--  * This change is due to channel-specific return behavior and varying feature importance 
--    across channels; separate models allow us to capture these nuances more effectively and improve overall predictive performance.
--  * NEW FEATURE: store_name. This is meant to be a retail-specific label, but a label exists 
--    for eComm orders as well (mostly from returns initiated via customer service rather than 
--    online self-service). This is a RAW categorical feature, so the model can learn any signal it carries without risk of leakage.
--  * REMOVED FEATURES: prior_kept_same_size, days_since_last_order - model performance was not 
--    materially impacted by their removal, and this simplifies the feature set and reduces the 
--    data freshness lag (no need to wait for a customer's next order to update their return propensity after a kept-in-size purchase).
--  * These features have been removed at the Python script level only - they still exist in the SQL 
--    for reference and potential future use, but they are no longer selected in the final output.
--  * Hash-based sampling strategy added to the QUALIFY clause for more efficient and reproducible 
--    sampling at scale with custom seed implementation.
-- VERSION 4.1.1:
--  * QUALIFY amended to include Google's built in FARM_FINGERPRINT function for more efficient random sampling at scale. 
--    This is a deterministic hash function that produces a consistent "random" value for each input, allowing for 
--    reproducible sampling without the overhead of generating random numbers on the fly. 
--    The sample size can be adjusted with the `sample_rows` variable.
-- VERSION 4.1.0:
--  * NEW NEGATIVE FEATURE: prior_kept_same_size — per ORDER LINE, the count of this customer's
--    prior KEPT order lines (return_qty = 0) in the SAME size+width combo, over a 3-year
--    point-in-time lookback (strictly earlier days; the line's own / same-day rows are
--    excluded).
--    SIGNAL: a customer who has repeatedly kept a given size+width has a *validated* fit
--    for it — a strong NEGATIVE predictor of return on a new line in that same size. The
--    raw `size`/`width` categoricals only carry population-level fit signal; this carries
--    per-customer, per-size fit confidence, which is the dominant driver of fit-related
--    returns in footwear/apparel. New customers and never-before-bought sizes get 0
--    (size-specific cold-start, complementary to is_new_customer / prior_return_rate).
--  * ADDED days_since_last_order, which captures recency of customer engagement and is likely
--  * ADDED customer_tenure_days, which captures customer lifecycle stage and is likely predictive of 
--    return propensity (e.g. new customers may be more likely to return due to fit uncertainty, while 
--    very tenured customers may be more likely to return due to looser return habits).
-- VERSION 4.0.2:
--  * CATEGORICAL STRATEGY CHANGE: removed all nine point-in-time target encodings
--    (style / color / state / material / department / fit / toe / month / dow). Those
--    columns are now emitted RAW for LightGBM / CatBoost native categorical handling.
--  * Removed `te_smoothing` and the `base_rate` smoothing prior — only the TEs used them.
--  * Restored raw `size` and `width` (previously folded into fit_te) plus raw
--    `merchandise_department`; the model now learns the department x size x width
--    interaction directly via tree splits.
--  * Replaced the derived `is_ecomm` binary with raw `channel_type` (categorical).
--  * LABEL BUG FIX: parenthesized the return/exchange OR so the 90-day window now
--    applies to BOTH return and exchange events. Previously, operator precedence
--    (AND binds tighter than OR) meant the window applied ONLY to exchanges, so
--    returns at ANY latency were labeled positive — contaminating the label and every
--    feature built on it. See the inline note at the label.
-- VERSION 4.0.1:
--  * REMOVED FOOTWEAR FILTER: singular model now applies to all orders
-- VERSION 4.0.0:
--  * MAIN FIX: is_real_order removed as a filter
--  * return definition changed from any return event to return OR exchange events (both are costly for the business, and we want to capture both in the propensity model)
--  * model includes both retail and eComm orders - increase tree depth by 1 to allow for channel interaction effects (e.g. certain styles may only be return-prone in eComm, not retail)
--  * label window start moved back 1 year to pull more historical data for training (3 years total, with 3-year history lookback)
--  * added order_month for seasonality capture (month of order placement)
--  * added order_dow for day-of-week patterns
-- =============================================================================

DECLARE label_start    DATE  DEFAULT DATE_SUB(CURRENT_DATE(), INTERVAL 3 YEAR);
DECLARE label_end      DATE  DEFAULT DATE_SUB(CURRENT_DATE(), INTERVAL 90 DAY);
DECLARE history_start  DATE  DEFAULT DATE_SUB(CURRENT_DATE(), INTERVAL 3 YEAR);
DECLARE sample_rows    INT64 DEFAULT 100000;   -- pull the full 100000 if exporting to CSV/BigQuery (not Sheets)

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
    ABS(SUM(o.discounts))                AS discount_amount,
    -- LABEL: any return OR exchange event within 90 days of placement.
    -- NOTE (v4.0.1b fix): the OR is now parenthesized so the 90-day window applies to
    -- BOTH branches. Without the parens, AND's higher precedence bound the window only
    -- to exchanges, so returns at any latency leaked in as positives.
    MAX(CASE
          WHEN (o.return_quantity > 0 OR o.exchanged_quantity > 0)
           AND DATE_DIFF(o.effective_date, o.order_created_date, DAY) BETWEEN 0 AND 90
          THEN 1 ELSE 0
        END)                             AS returned_within_90d -- (returned OR exchanged) AND within 90 days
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

  -- LABEL --------------------------------------------------------------------
  lb.returned_within_90d,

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

-- labeled window: matured rows only (full 90-day observation window).
-- This already prevents right-censoring — recent, not-yet-matured orders are excluded.
WHERE lb.order_created_date BETWEEN label_start AND label_end

-- random sample, natural class balance
QUALIFY ROW_NUMBER() OVER (
  ORDER BY FARM_FINGERPRINT(CONCAT(CAST(shopify_order_line_id AS STRING), 'seed_2')) 
) <= sample_rows;