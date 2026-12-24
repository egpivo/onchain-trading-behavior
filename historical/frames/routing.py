"""F7 routing: classify the parent transaction's entry contract (tx.to). Only addresses with an official / verified provenance receive a mechanism label; everything else is UNKNOWN.
Sources (consulted 2026-10-26; documentation and existing forensic records only, no RPC):
  Uniswap universal-router deploy-addresses/mainnet.json and developers.uniswap.org v3 / v4 deployment pages; UniswapX README (mainnet reactors); docs.cow.fi core contracts;
  1inch limit-order-protocol README (AggregationRouterV6); 0xProject contract-addresses addresses.json (chain 1 exchangeProxy);
  P2 forensics (Blockscout verified source name 'StrategyExecutor', realdata/lp_strategy_p2/forensics/data/b2_endpoint_names.json at 79287ab5)."""
TARGET = "0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640"
UR = "github.com/Uniswap/universal-router deploy-addresses/mainnet.json; developers.uniswap.org v4 deployments"
VERIFIED = {
    "0xef1c6e67703c7bd7107eed8303fbe6ec2554bf6b": ("UNIVERSAL_ROUTER", "Uniswap UniversalRouter (v1)", UR),
    "0x76d631990d505e4e5b432eedb852a60897824d68": ("UNIVERSAL_ROUTER", "Uniswap UniversalRouter", UR),
    "0x3fc91a3afd70395cd496c647d5a6cc9d4b2b7fad": ("UNIVERSAL_ROUTER", "Uniswap UniversalRouter (v1.2)", UR),
    "0x66a9893cc07d91d95644aedd05d03f95e1dba8af": ("UNIVERSAL_ROUTER", "Uniswap UniversalRouter (v4)", UR),
    "0x4c82d1fbfe28c977cbb58d8c7ff8fcf9f70a2cca": ("UNIVERSAL_ROUTER", "Uniswap Universal Router 2.1.1", UR),
    "0x23617e59a5925b2a4bf75d73ff6711cd0b29de85": ("UNIVERSAL_ROUTER", "Uniswap Universal Router 2.1.2", UR),
    "0xe592427a0aece92de3edee1f18e0157c05861564": ("AGGREGATOR_ROUTER", "Uniswap V3 SwapRouter", "developers.uniswap.org v3 ethereum deployments"),
    "0x68b3465833fb72a70ecdf485e0e4c7bd8665fc45": ("AGGREGATOR_ROUTER", "Uniswap SwapRouter02", "developers.uniswap.org v3 ethereum deployments"),
    "0x111111125421ca6dc452d289314280a0f8842a65": ("AGGREGATOR_ROUTER", "1inch AggregationRouterV6", "github.com/1inch/limit-order-protocol README"),
    "0xdef1c0ded9bec7f1a1670819833240f027b25eff": ("AGGREGATOR_ROUTER", "0x ExchangeProxy", "github.com/0xProject/protocol contract-addresses addresses.json (chain 1)"),
    "0x9008d19f58aabd9ed0d60971565aa8510560ab41": ("INTENT_SETTLEMENT", "CoW Protocol GPv2Settlement", "docs.cow.fi core contracts"),
    "0x00000011f84b9aa48e5f8aa8b9897600006289be": ("INTENT_SETTLEMENT", "UniswapX V2 Dutch Order Reactor", "github.com/Uniswap/UniswapX README"),
    "0x0000000015757c461808ea25eb309638b62681cf": ("INTENT_SETTLEMENT", "UniswapX V3 Dutch Order Reactor", "github.com/Uniswap/UniswapX README"),
    "0x6000da47483062a0d734ba3dc7576ce6a0b645c4": ("INTENT_SETTLEMENT", "UniswapX Exclusive Dutch Order Reactor", "github.com/Uniswap/UniswapX README"),
    "<withheld operator contract 1>": ("AUTOMATION_EXECUTOR", "StrategyExecutor (verified source)", "P2 forensics b2_endpoint_names.json (Blockscout verified)"),
    "<withheld operator contract 2>": ("AUTOMATION_EXECUTOR", "StrategyExecutor (verified source)", "P2 forensics b2_endpoint_names.json (Blockscout verified)"),
    "<withheld operator contract 3>": ("AUTOMATION_EXECUTOR", "StrategyExecutor (verified source)", "P2 forensics b2_endpoint_names.json (Blockscout verified)"),
}
SUPPORTED_INFERENCE = {
    "<withheld operator contract 4>": "E1: contract trading its own balances; 107 submitter EOAs (P2 forensics); no mechanism label",
    "<withheld operator contract 5>": "E2: contract trading its own balances, often multi-venue (P2 forensics); no mechanism label",
}
NOT_VERIFIED_NOTED = {"0x1111111254eeb25477b68fb85ed929f73a960582": "widely reported as 1inch AggregationRouterV5; official source not located in Phase 0 -> UNKNOWN"}


def classify(to):
    """returns (category, evidence)"""
    t = (to or "").lower()
    if t == TARGET: return "DIRECT_POOL", "VERIFIED"
    if t in VERIFIED: return VERIFIED[t][0], "VERIFIED"
    if t in SUPPORTED_INFERENCE: return "UNKNOWN", "SUPPORTED_INFERENCE"
    return "UNKNOWN", "UNKNOWN"
