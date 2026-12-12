# Contributing

This is a personal research project, maintained in spare time: issues and pull requests are
welcome, but answers are not guaranteed.

- **Bug reports**: please give the GPU, driver version, OS, graphics API (D3D12 or Vulkan),
  the command you ran and the full output.
- **Code**: identifiers and comments are in French; English is fine in discussions and pull
  requests.
- **Before a pull request**: run the test suite and the mutation tests, on AC power if you
  report timings:

  ```bat
  .venv\Scripts\python.exe -m pytest -q
  .venv\Scripts\python.exe tools\mutations.py
  ```

- **New physics**: add a test against an exact formula or an independent reference
  (quadrature, Mitsuba 3), and a mutation that the test catches.
