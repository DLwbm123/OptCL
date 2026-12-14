from phases import run, cfg

if __name__ == "__main__":
    assert cfg["primary"] == "uniform"
    run()
