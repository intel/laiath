---
description: "Create a slash command in .claude/commands/laiath/."
---

# Create New Slash Command

Create a new slash command in the `.claude/commands/laiath/` directory based on user requirements.

## Usage

```
/laiath:create-command <command-name> <description>
```

**Example**:
```
/laiath:create-command review-pr Check PR code changes against project guidelines
```

## Execution Steps

### 1. Parse Input

Extract from user input:
- **Command name**: Use kebab-case (e.g., `review-pr`)
- **Description**: What the command should accomplish

### 2. Analyze Requirements

Determine command type based on description:
- **Initialization**: Read docs, establish context
- **Pre-development**: Read guidelines, check dependencies
- **Code check**: Validate code quality and guideline compliance
- **Recording**: Record progress, questions, structure changes
- **Generation**: Generate docs, code templates

### 3. Generate Command Content

Based on command type, generate appropriate content:

**Simple command** (1-3 lines):
```markdown
Concise instruction describing what to do
```

**Complex command** (with steps):
```markdown
# Command Title

Command description

## Steps

### 1. First Step
Specific action

### 2. Second Step
Specific action

## Output Format (if needed)

Template
```

### 4. Create Files

Create the file:
- `.claude/commands/laiath/<command-name>.md`

### 5. Confirm Creation

Output result:
```
[OK] Created Slash Command: /<command-name>

File path:
- .claude/commands/laiath/<command-name>.md

Usage:
/laiath:<command-name>

Description:
<description>
```

## Command Content Guidelines

### [OK] Good command content

1. **Clear and concise**: Immediately understandable
2. **Executable**: AI can follow steps directly
3. **Well-scoped**: Clear boundaries of what to do and not do
4. **Has output**: Specifies expected output format (if needed)

### [X] Avoid

1. **Too vague**: e.g., "optimize code"
2. **Too complex**: Single command should not exceed 100 lines
3. **Duplicate functionality**: Check if similar command exists first

## Naming Conventions

| Command Type | Prefix | Example |
|--------------|--------|---------|
| Session Start | `start` | `start` |
| Pre-development | `before-` | `before-<layer>-dev` |
| Check | `check-` | `check-<layer>` |
| Record | `record-` | `record-session` |
| Generate | `generate-` | `generate-api-doc` |
| Update | `update-` | `update-changelog` |
| Other | Verb-first | `review-code`, `sync-data` |

## Example

### Input
```
/laiath:create-command review-pr Check PR code changes against project guidelines
```

### Generated Command Content
```markdown
# PR Code Review

Check current PR code changes against project guidelines.

## Steps

### 1. Get Changed Files
```bash
git diff main...HEAD --name-only
```

### 2. Output Review Report

Format:

## PR Review Report

### Changed Files
- [file list]

### Check Results
- [OK] Passed items
- [X] Issues found

### Suggestions
- [improvement suggestions]
```
