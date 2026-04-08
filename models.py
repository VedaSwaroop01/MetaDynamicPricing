# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Data models for the Dynamic Pricing Env Environment.

The dynamic_pricing_env environment is a simple test environment that echoes back messages.
"""

from openenv.core.env_server.types import Action, Observation
from pydantic import Field


class DynamicPricingAction(Action):
    """Action for the Dynamic Pricing Env environment - just a message to echo."""
    price_multiplier: float = Field(ge=0.5,le=1.5, description="Bidirectional price lever based on demand")


class DynamicPricingObservation(Observation):
    """Observation from the Dynamic Pricing Env environment - the echoed message."""
    stock: int = Field(description="Remaining stock")
    days_remaining: int = Field(description="Days left for expiry")
    price: float = Field(description="Base price")
    demand_factor: float = Field(description="Multiplier of sales")
    current_day: int = Field(description="Current day")