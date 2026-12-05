# PolarBayes

[![codecov](https://codecov.io/gh/CDCgov/polarbayes/graph/badge.svg?token=EWKVIJX01Y)](https://codecov.io/gh/CDCgov/polarbayes)

PolarBayes is a Python package for converting Bayesian inference output into ["tidy data"](https://tidyr.tidyverse.org/articles/tidy-data.html) format dataframes.

It aims to be a spiritual Python port of the [tidybayes](https://mjskay.github.io/tidybayes/) package for the [R](https://www.r-project.org/) and [tidyverse](https://www.tidyverse.org/) ecosystem. It substitutes [polars](https://docs.pola.rs/user-guide/getting-started/) for the tidyverse and [xarray](https://xarray.dev/) [`DataTree`](https://python.arviz.org/projects/base/en/stable/tutorial/WorkingWithDataTree.html) objects created in and used by [ArviZ](https://python.arviz.org/en/stable/index.html)) for [`posterior::draws_df`](https://mc-stan.org/posterior/reference/draws_df.html) objects.

## Installation
You can install the development version of PolarBayes within an individual Python [project](https://docs.astral.sh/uv/concepts/projects/) (recommended) or within an [environment](https://docs.astral.sh/uv/pip/environments/) using any Python package management tool that supports `git` remotes, including [`uv`](https://docs.astral.sh/uv/), [`poetry`](https://python-poetry.org/), and [`pip`](https://pip.pypa.io/en/stable/index.html).

For example, this adds PolarBayes at the project level using `uv`:
```shell
uv add git+https://github.com/cdcgov/polarbayes.git
```

This installs PolarBayes at the environment level using `pip`:

```shell
pip install git+https://github.com/cdcgov/polarbayes.git
```

## Getting Started
If you've used tidybayes before, jump right in with the [PolarBayes quickstart for tidybayes users](docs/quickstart_for_tidybayes_users.md). A full tutorial that assumes no prior knowlege of tidybayes is [in progress](https://github.com/CDCgov/polarbayes/issues/37).

## Documentation
See the [PolarBayes documentation](https://cdcgov.github.io/polarbayes/) for additional getting started information, tutorials, and an API reference.

PolarBayes also provides [point and interval summaries](docs/summaries.md) directly
from ArviZ draws or Polars frames:

```python
import polarbayes as pb

summary = pb.summarize_draws(
    data,
    var_names=["mu", "theta"],
    point="mean",
    interval="hdi",
    prob=[0.5, 0.95],
)
```


## General Disclaimer
This repository was created for use by CDC programs to collaborate on public health related projects in support of the [CDC mission](https://www.cdc.gov/about/organization/mission.htm).  GitHub is not hosted by the CDC, but is a third party website used by CDC and its partners to share information and collaborate on software. CDC use of GitHub does not imply an endorsement of any one particular service, product, or enterprise.

## Public Domain Standard Notice
This repository constitutes a work of the United States Government and is not
subject to domestic copyright protection under 17 USC § 105. This repository is in
the public domain within the United States, and copyright and related rights in
the work worldwide are waived through the [CC0 1.0 Universal public domain dedication](https://creativecommons.org/publicdomain/zero/1.0/).
All contributions to this repository will be released under the CC0 dedication. By
submitting a pull request you are agreeing to comply with this waiver of
copyright interest.

## License Standard Notice
This repository is licensed under ASL v2 or later.

This source code in this repository is free: you can redistribute it and/or modify it under
the terms of the Apache Software License version 2, or (at your option) any
later version.

This source code in this repository is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the Apache Software License for more details.

You should have received a copy of the Apache Software License along with this
program. If not, see http://www.apache.org/licenses/LICENSE-2.0.html

The source code forked from other open source projects will inherit its license.

## Privacy Standard Notice
This repository contains only non-sensitive, publicly available data and
information. All material and community participation is covered by the
[Disclaimer](https://github.com/CDCgov/template/blob/master/DISCLAIMER.md)
and [Code of Conduct](https://github.com/CDCgov/template/blob/master/code-of-conduct.md).
For more information about CDC's privacy policy, please visit [http://www.cdc.gov/other/privacy.html](https://www.cdc.gov/other/privacy.html).

## Contributing Standard Notice
Anyone is encouraged to contribute to the repository by [forking](https://help.github.com/articles/fork-a-repo)
and submitting a pull request. (If you are new to GitHub, you might start with a
[basic tutorial](https://help.github.com/articles/set-up-git).) By contributing
to this project, you grant a world-wide, royalty-free, perpetual, irrevocable,
non-exclusive, transferable license to all users under the terms of the
[Apache Software License v2](http://www.apache.org/licenses/LICENSE-2.0.html) or
later.

All comments, messages, pull requests, and other submissions received through
CDC including this GitHub page may be subject to applicable federal law, including but not limited to the Federal Records Act, and may be archived. Learn more at [http://www.cdc.gov/other/privacy.html](http://www.cdc.gov/other/privacy.html).

## Records Management Standard Notice
This repository is not a source of government records but is a copy to increase
collaboration and collaborative potential. All government records will be
published through the [CDC web site](http://www.cdc.gov).
