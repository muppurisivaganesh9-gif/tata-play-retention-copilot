"""Run the complete four-part capstone in dependency order."""

import part_a
import part_b
import part_c
import copilot


def main():
    """Generate source data, then run Parts A through D in order."""
    part_a.run()
    part_b.run()
    part_c.run()
    copilot.run()


if __name__ == "__main__":
    main()
