# Contributing to Medical LLM Fine-tuning Project

Thank you for your interest in contributing to this project! This document provides guidelines for contributing.

## How to Contribute

### Reporting Issues

If you find a bug or have a suggestion:

1. Check if the issue already exists in the [Issues](../../issues) section
2. If not, create a new issue with:
   - Clear title and description
   - Steps to reproduce (for bugs)
   - Expected vs actual behavior
   - Your environment details (OS, GPU, Python version)

### Submitting Changes

1. **Fork the repository**
   ```bash
   git clone https://github.com/yourusername/medical-llm-finetuning.git
   cd medical-llm-finetuning
   ```

2. **Create a feature branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **Make your changes**
   - Follow the existing code style
   - Add comments for complex logic
   - Update documentation if needed

4. **Test your changes**
   ```bash
   # Run training with small dataset
   python main.py train
   
   # Run evaluation
   python main.py evaluate
   ```

5. **Commit your changes**
   ```bash
   git add .
   git commit -m "Add: brief description of your changes"
   ```

6. **Push to your fork**
   ```bash
   git push origin feature/your-feature-name
   ```

7. **Create a Pull Request**
   - Provide a clear description of the changes
   - Reference any related issues
   - Wait for review and address feedback

## Code Style Guidelines

- Follow PEP 8 for Python code
- Use meaningful variable and function names
- Add docstrings for functions and classes
- Keep functions focused and modular

## Areas for Contribution

We welcome contributions in these areas:

- **New Features**: Additional evaluation metrics, new training strategies
- **Documentation**: Improve README, add tutorials, translate docs
- **Bug Fixes**: Fix reported issues
- **Performance**: Optimize training speed, reduce memory usage
- **Testing**: Add unit tests, integration tests
- **Dataset Support**: Add support for new medical datasets

## Development Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Set up environment variables:
   ```bash
   export OPENAI_API_KEY="your-key"
   export OPENAI_BASE_URL="https://api.openai.com/v1/"
   ```

3. Download test data:
   ```bash
   python main.py download
   ```

## Questions?

Feel free to open an issue for any questions about contributing!

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
