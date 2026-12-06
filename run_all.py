"""Run the complete four-part capstone in dependency order."""
import part_a,part_b,part_c,part_d

def main():
    """Generate source data, then run Parts A through D in order."""
    part_a.run(); part_b.run(); part_c.run(); part_d.run()
if __name__=='__main__': main()
