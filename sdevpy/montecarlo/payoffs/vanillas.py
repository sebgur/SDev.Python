import datetime as dt
import numpy as np
from sdevpy.montecarlo.payoffs.basic import Max, Abs, Terminal
from sdevpy.instruments.constants import OptionType, string_to_optiontype


# ToDo: simplify/reuse/explain these 3 very similar methods here.


def make_vanilla_option_payoff(payoff, strike: float, optiontype: str):
    """ Create a vanilla option on top of a given payoff """
    optiontype_ = string_to_optiontype(optiontype)
    match optiontype_:
        case OptionType.CALL:
            option_payoff = Max([payoff - strike, 0.0])
        case OptionType.PUT:
            option_payoff = Max([strike - payoff, 0.0])
        case OptionType.STRADDLE:
            option_payoff = Abs(payoff - strike)
        case _:  # pragma: no cov
            raise ValueError(f"Invalid option type: {optiontype}")

    return option_payoff


def make_vanilla_option(name: str, strike: float, optiontype: str, expiry: dt.datetime):
    """ Create a vanilla option on a simple index """
    optiontype_ = string_to_optiontype(optiontype)
    match optiontype_:
        case OptionType.CALL:
            payoff = Max([Terminal(name, expiry) - strike, 0.0])
        case OptionType.PUT:
            payoff = Max([strike - Terminal(name, expiry), 0.0])
        case OptionType.STRADDLE:
            payoff = Abs(Terminal(name, expiry) - strike)
        case _:  # pragma: no cov
            raise ValueError(f"Invalid option type: {optiontype}")

    return payoff


def vanilla_option(spot, strike: float, optiontype):
    """ Vanilla option given spot """
    match optiontype:
        case OptionType.CALL:
            payoff = np.maximum(spot - strike, 0.0)
        case OptionType.PUT:
            payoff = np.maximum(strike - spot, 0.0)
        case OptionType.STRADDLE:
            payoff = np.abs(spot - strike)
        case _:
            raise ValueError("Invalid option type")

    return payoff


if __name__ == "__main__":
    expiry = dt.datetime(2026, 12, 15)
    payoff = make_vanilla_option('SPX', 100, 'call', expiry)
    print(payoff)
