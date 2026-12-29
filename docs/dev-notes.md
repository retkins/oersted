# Developer Notes

## Error Handling

Care has been provided throughout the library to identify locations where error
conditions may occur, and to gracefully handle those conditions. Generally, the program
will report those issues to the user in the form of Rust errors or Python exceptions. 
When using the Python API, errors that occur in the Rust core will be reported as 
exceptions. 

However, some error conditions in the Rust core will not be reported as errors; instead,
the program will panic (crash). These are usually in places that would be identified 
through basic testing, e.g. length mismatches on arrays *that are not provided
by the user*. In many cases, the Rust compiler needs assertions on these conditions
regardless, for autovectorizing hot loops. 

In short: program errors caused by bad user input will be reported to the user, 
program errors caused by bugs will crash. 