variable "region" {
  description = "AWS region for everything in this lab."
  type        = string
  default     = "us-east-1"
}

variable "name" {
  description = "Name used for the Lambda function, the AppSync API and the IAM role."
  type        = string
  default     = "sse-reconnect"
}

variable "role_path" {
  description = "IAM path for the Lambda execution role."
  type        = string
  default     = "/"
}

variable "permissions_boundary_arn" {
  description = "Optional permissions boundary for the Lambda execution role (some accounts require one)."
  type        = string
  default     = null
}

variable "tags" {
  description = "Tags added to every resource that supports tags."
  type        = map(string)
  default     = {}
}

variable "stream_timeout" {
  description = "Lambda timeout in seconds. The stream is cut after this long, then the browser reconnects."
  type        = number
  default     = 6
}
