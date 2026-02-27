# DEX Aggregator API Comparison

Research on rate limits, protocol fees, and API requirements for ParaSwap, KyberSwap, and Odos.
Focused on quoting wstETH/ETH swaps on Ethereum mainnet.

Last updated: 2026-02-27

---

## Rate Limits

### ParaSwap (now Velora)

| Tier | Rate Limit | Cost |
|------|-----------|------|
| Free (default) | Recommended 1 req/s; enforced ~2,500 req / 5 min (~8.3 req/s) | Free, no API key needed |
| Velora Pro | Higher (custom) | Apply via form |

- No API key required for free tier
- HTTP 429 on exceed, use exponential backoff
- Optional `partner` query param for tracking
- Most generous free tier of the three

Sources:
- https://help.velora.xyz/en/articles/6570060-about-api-rate-limits
- https://github.com/gnosis/gp-v2-services/issues/1535 (ParaSwap engineer disclosed 2,500/5min)

### KyberSwap

| Tier | Rate Limit | Cost |
|------|-----------|------|
| No client ID | Stricter (exact number not published) | Free |
| With `X-Client-Id` header | Standard (number not published) | Free |
| Whitelisted client ID | Higher (custom) | Contact bd@kyber.network |

- Set `X-Client-Id` header to any string (e.g. app name) to avoid strictest limits
- IP silently blocked ~1 hour if you keep hitting after rate limit errors
- No self-service API key portal
- Legacy API: 60 req/min per IP
- ZaaS (Zap as a Service, separate product for LP zaps): 10 req / 10s without whitelisting

Sources:
- https://docs.kyberswap.com/kyberswap-solutions/kyberswap-aggregator/aggregator-api-specification/evm-swaps
- https://docs.kyberswap.com/kyberswap-solutions/kyberswap-zap-as-a-service/kyberswap-zap-as-a-service-zaas-api/zaas-http-api

### Odos

| Tier | Rate Limit | Monthly Cap | Daily Cap | Cost |
|------|-----------|-------------|-----------|------|
| V3 Public (free) | 1 RPS | 20,000 | 1,000 | Free, but 3 bps protocol fee on swaps |
| V2 Legacy (free) | ~2 RPS (600/5min) | — | — | Free, 5 bps protocol fee |
| Builder | 10 RPS | 3,000,000 | — | $299/month, no API fee |
| Scale | 10 RPS | 5,000,000 | — | $449/month, no API fee |
| Enterprise | Custom | Custom | Custom | Custom |

- Registration required via https://enterprise.odos.xyz/ for V3
- Most restrictive free tier (1,000 requests/day cap)

Sources:
- https://docs.odos.xyz/build/api_pricing
- https://docs.odos.xyz/build/api-docs

---

## Protocol Fees

### ParaSwap — No base fee, takes 50% of positive slippage

- **0 bps** explicit protocol fee on quoted price
- Revenue from **positive slippage capture**: when execution beats quote, ParaSwap keeps **50%** of surplus, user gets other 50%
- Quoted price = what you get (assuming no positive slippage)
- Partner fee configurable up to 200 bps via `partnerFeeBps`
- For Delta orders: surplus capped at 1% by default (`isCapSurplus`)
- Prior to ParaSwap v3, 100% of positive slippage went to users

Sources:
- https://developers.velora.xyz/augustus-swapper
- https://developers.velora.xyz/api/velora-api/velora-delta-api/build-a-delta-order-to-sign
- https://developers.velora.xyz/api/velora-api/velora-market-api/build-parameters-for-transaction

### KyberSwap — No base fee on major chains, takes 100% of positive slippage

- **0 bps** on major chains (Ethereum)
- 0.04% stablecoin / 0.1% non-stablecoin on smaller chains
- **100% of positive slippage** captured by KyberSwap since May 2023 — user never gets better than quoted
- 50% of collected fees to KyberDAO, 50% to team
- Partner fee configurable via `feeAmount` + `isInBps` + `chargeFeeBy` API params
- `chargeFeeBy`: `currency_in` or `currency_out`

Sources:
- https://docs.kyberswap.com/kyberswap-solutions/fee-schedule
- https://docs.kyberswap.com/kyberswap-solutions/kyberswap-aggregator/faq
- https://x.com/KyberNetwork/status/1659110042774142978 (positive slippage announcement)
- https://docs.kyberswap.com/kyberswap-solutions/kyberswap-aggregator/aggregator-api-specification/evm-swaps

### Odos — Explicit protocol fee, embedded in quote

Protocol fees by order type:

| Order Type | Volatile/Custom | Stablecoins/Wrapped |
|---|---|---|
| Market Orders | 15 bps | 3 bps |
| Protected Swap | 25 bps | 5 bps |
| Cross-Chain | 25 bps | 25 bps |

- wstETH/ETH likely classified as stablecoin/wrapped pair: **3 bps**
- Fee deducted from **output tokens** at smart contract level
- **Already baked into the quoted price** — `outAmounts` from `/quote` is net of fees
- Free V3 API tier adds additional 3 bps API fee; paid tiers ($299+/mo) remove it
- Positive slippage also captured by router contract
- Partner fees: 80% to partner, 20% to Odos

To recover pre-fee output: `pre_fee_output = observed_output / (1 - fee_rate)`

Sources:
- https://docs.odos.xyz/build/fees
- https://docs.odos.xyz/build/api_pricing
- https://docs.odos.xyz/build/partner_code
- https://github.com/odos-xyz/odos-router-v2/blob/main/contracts/OdosRouterV2.sol

---

## Tips for Avoiding Rate Limits

### How rate limiting works per aggregator

**ParaSwap**: IP-based. No API key or authentication — the 2,500/5min rolling window is tracked per IP. Returns HTTP 429 when exceeded.

**KyberSwap**: Primarily IP-based. The `X-Client-Id` header is a self-declared string with no registration or verification — anyone can set it to anything. It likely works as a tier selector rather than an identity key:
- No `X-Client-Id` → aggressive per-IP limit (assumes bot/scraper)
- With `X-Client-Id` → more generous per-IP limit (assumes real integration)
- Whitelisted `X-Client-Id` → registered server-side, possibly per-ID tracking with higher limits
- Since there's no auth, IP is almost certainly the real enforcement mechanism

KyberSwap also recommends passing the `sender` parameter (wallet address) to avoid being rate-limited by underlying DEX liquidity sources that they route through.

**Odos**: Account-based for V3 (registration required at enterprise.odos.xyz). The daily/monthly caps are tracked per account, not per IP.

### General tips

1. **Always set identifying headers** — KyberSwap's `X-Client-Id`, ParaSwap's `partner` param. Even if optional, they signal you're a real integration and may unlock higher limits.
2. **Implement exponential backoff on 429s** — all three return 429 on rate limit. Back off and retry. KyberSwap is especially punitive: continuing to hit after a 429 triggers a silent ~1 hour IP block.
3. **Spread requests evenly** — ParaSwap's 2,500/5min rolling window means bursts can trigger 429s even if your average rate is under the limit. Use a token bucket or leaky bucket rate limiter.
4. **Don't retry immediately** — especially with KyberSwap. Wait at least a few seconds after a 429 before retrying.
5. **Stagger across aggregators** — if querying all three, interleave requests rather than blasting one then the next. This maximizes throughput across the combined free tiers.
6. **For Odos at scale, pay** — the free V3 tier's 1,000/day cap is too low for any serious quoting. The Builder plan ($299/mo) gives 3M/month at 10 RPS.
